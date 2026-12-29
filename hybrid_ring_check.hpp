#pragma once

#include "hybrid_add_check.hpp"
#include "hybrid_ring.cuh"
#include "hybrid_cta_ring.cuh"
#include <array>

#ifndef HYBRID_RING_WEIGHT
#define HYBRID_RING_WEIGHT 0.5f
#endif

namespace hybrid_ring_reference {

inline unsigned count_bits(uint32_t mask) {
    unsigned n = 0;
    for (; mask; mask &= mask - 1) ++n;
    return n;
}

inline uint32_t half_bits(float x) {
    const __half h = __float2half_rn(x);
    uint16_t bits;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

struct Port {
    uint64_t unique{}, unique_nonempty{}, unique_bits{}, applications{}, nonempty_applications{}, applied_bits{};
    uint64_t startup_or_zero{}, repeated{}, stale{};
    uint64_t differs_opposite{}, direct_state_changes{}, direct_spike_changes{};
    uint64_t cycle_low_sum{}, cycle_high_sum{}, tick_low_sum{}, tick_high_sum{}, exact_tick_counts{};
};

// Every warp emits exactly one CUDA0 spike at tick 0 (published at tick 1).
// Its tonic Tensor neuron starts inhibiting the emitter on tick 1. Silent
// recipients stay below threshold, including when the same pulse is reused.
inline std::vector<float> marker_weights(int t,int c,int e,int w,int blocks,bool sustained=false) {
    const int stride=hybrid_reference::weight_stride(t,c,e);
    const float remote=std::abs(fast_reference::half_round(HYBRID_RING_WEIGHT));
    std::vector<float> all(size_t(w)*blocks*stride);
    for(int warp=0;warp<w*blocks;++warp) {
        float* slab=all.data()+size_t(warp)*stride;
        float* incoming=slab+fast_reference::weight_stride(t,1);
        float* cuda_bias=incoming+c*e*32;
        const int lane=(warp%w)%16;
        std::fill_n(cuda_bias,c*32,-(remote+0.125f));
        cuda_bias[lane]=1.125f+remote;
        slab[t*256+lane]=1.125f;
        if (!sustained) incoming[lane]=-(cuda_bias[lane]+remote+1.f);
    }
    return all;
}

inline bool fail(const char* why, int warp, unsigned step, int port = -1) {
    std::fprintf(stderr,"ring replay FAILED: %s, warp=%d step=%u port=%d\n",why,warp,step,port);
    return false;
}

struct Replay {
    int t, c, e, tensor_n, n;
    const float *mat, *tensor_bias, *incoming, *cuda_bias, *outgoing;
    const float leak = fast_reference::half_round(FAST_LIF_LEAK);
    const float remote_weight = fast_reference::half_round(HYBRID_RING_WEIGHT);
    std::vector<float> voltage, drive;
    std::vector<uint32_t> spikes;

    Replay(int tiles, int groups, int edges, const float* weights)
        : t(tiles), c(groups), e(edges), tensor_n(128*t), n(tensor_n+32*c), mat(weights),
          tensor_bias(mat+256*t), incoming(tensor_bias+tensor_n), cuda_bias(incoming+32*c*e),
          outgoing(cuda_bias+32*c), voltage(n), drive(n), spikes(n) {}

    uint32_t output_mask() const {
        uint32_t mask = 0;
        for (int lane=0; lane<16; ++lane) mask |= spikes[tensor_n+lane] << lane;
        return mask;
    }

    uint32_t lane_pair(int lane) const {
        return half_bits(voltage[tensor_n+lane]) | (half_bits(voltage[tensor_n+32+lane]) << 16);
    }

    // Reconstruct from the *accepted* inputs, irrespective of sender tick.
    // Gather from logical [row,column] CPU matrix entries. Fixture sums of
    // signed dyadic weights and bias are exact in each Tensor Core partial.
    void step(std::array<uint32_t,2> masks, std::array<Port,2>& ports,uint32_t global_mask=0,Port* global_port=nullptr) {
        using fast_reference::device_cell;
        using fast_reference::half_fma;
        using fast_reference::half_round;
        for (int tile=0; tile<t; ++tile) {
            const int src_base = 128*((tile+1)%t);
            for (int r=0; r<16; ++r) for (int col=0; col<8; ++col) {
                const int dst = 128*tile + device_cell(r,col);
                float sum = tensor_bias[dst];
                for (int k=0; k<16; ++k)
                    if (spikes[src_base+device_cell(8*(k/8)+col,k%8)]) sum += mat[256*tile+16*r+k];
                if (dst < 32*c) sum = half_fma(outgoing[dst], float(spikes[tensor_n+dst]),sum);
                drive[dst] = sum;
            }
        }
        for (int group=0; group<c; ++group) for (int lane=0; lane<32; ++lane) {
            const int cell = group*32+lane, dst = tensor_n+cell;
            float sum = cuda_bias[cell];
            for (int k=0; k<e; ++k) {
                const int slot = 2*((group/2+k)%(2*t))+((group%2)^((k/(2*t))%2));
                const int src = 32*slot + (lane^(k/(4*t)));
                if (spikes[src]) sum = half_fma(incoming[(group*e+k)*32+lane],1.f,sum);
            }
            if (group < 2) {
                const bool global_hit = group==0 && lane>=16 && ((global_mask>>(lane-16))&1u);
                const bool hit = global_hit || ((masks[group]>>lane)&1u);
                const float with_remote = half_round(sum + (hit ? remote_weight : 0.f));
                if (hit) {
                    // Immediate causal effect at this very same prior state.
                    const float a=half_fma(leak,voltage[dst],sum), b=half_fma(leak,voltage[dst],with_remote);
                    const bool sa=a>=1.f, sb=b>=1.f;
                    Port& stats=global_hit ? *global_port : ports[group];
                    stats.direct_spike_changes += sa!=sb;
                    stats.direct_state_changes += sa!=sb || (!sa && !sb && a!=b);
                }
                sum=with_remote;
            }
            drive[dst]=sum;
        }
        for (int p=0; p<n; ++p) {
            const float u=half_fma(leak,voltage[p],drive[p]);
            spikes[p]=u>=1.f;
            voltage[p]=spikes[p]?0.f:u;
        }
    }
};

} // namespace hybrid_ring_reference

inline bool hybrid_ring_replay(int t, int c, int e, int route, int w, int blocks, unsigned steps,
                               const float* weights, const float* final_v, const uint32_t* final_s,
                               const RingTraceSample* trace,const CtaRingTraceSample* remote=nullptr) {
    using namespace hybrid_ring_reference;
    const bool global=route==10 || route==11 || route==12;
    if (((route<1 || route>5) && route!=9 && !global) || (global && !remote) || t<1 || c<2 || c>4*t || e<1 || w<1 || w>32 || blocks<1 ||
        steps>65535u || !weights || !final_v || !final_s || (!trace && steps)) return false;
    const int warps=w*blocks;
    const auto sample=[&](int warp,unsigned tick)->const RingTraceSample& {
        return trace[size_t(tick)*warps+warp];
    };
    std::vector<std::vector<uint64_t>> ends(warps,std::vector<uint64_t>(steps));
    uint64_t sent_nonempty=0, sent_bits=0;
    for (int warp=0; warp<warps; ++warp) for (unsigned tick=0; tick<steps; ++tick) {
        const auto& rec=sample(warp,tick);
        if ((rec.sent>>16)!=tick+1) return fail("sender tag",warp,tick);
        if (rec.before_store>rec.after_store || rec.after_store>rec.after_apply ||
            (tick && ends[warp][tick-1]>rec.before_store)) return fail("trace clock order",warp,tick);
        ends[warp][tick]=rec.after_apply;
        sent_nonempty+=(rec.sent&0xffffu)!=0;
        sent_bits+=count_bits(rec.sent&0xffffu);
    }
    std::array<Port,2> ports{};
    Port global_port{};
    std::vector<uint8_t> global_link_seen(blocks);
    uint64_t global_sent_bits=0, other_sm=0;
    uint64_t changed_v=0, changed_s=0, changed_any=0;
    for (int warp=0; warp<warps; ++warp) {
        const int warp_in_block=warp%w, base=warp-warp_in_block;
        const std::array<int,2> src = route==1 ? std::array<int,2>{warp,warp} :
            std::array<int,2>{base+(warp_in_block+w-1)%w,base+(warp_in_block+1)%w};
        std::array<unsigned,2> last{};
        std::array<std::vector<uint8_t>,2> seen{std::vector<uint8_t>(steps+1),std::vector<uint8_t>(steps+1)};
        std::vector<uint8_t> remote_seen(global && warp_in_block==0 ? steps+1 : 0);
        const float* slab=weights + size_t(warp)*hybrid_reference::weight_stride(t,c,e);
        Replay cpu(t,c,e,slab);
        for (unsigned tick=0; tick<steps; ++tick) {
            const auto& rec=sample(warp,tick);
            if ((rec.sent&0xffffu)!=cpu.output_mask()) return fail("published mask differs from replayed spikes",warp,tick);
            const std::array<uint32_t,2> raw{rec.raw_prev,rec.raw_next}, accepted{rec.accepted_prev,rec.accepted_next};
            std::array<uint32_t,2> masks{};
            for (int j=0; j<2; ++j) {
                const unsigned id=raw[j]>>16;
                const uint32_t bits=raw[j]&0xffffu;
                if (route==1 && raw[j]!=rec.sent) return fail("self did not read its own publication",warp,tick,j);
                if (id>steps || (!id && bits) || (id && raw[j]!=sample(src[j],id-1).sent))
                    return fail("raw packet does not match expected sender publication",warp,tick,j);
                if (id && rec.after_apply<sample(src[j],id-1).before_store)
                    return fail("observation precedes sender store bracket",warp,tick,j);
                const bool fresh=id>last[j];
                const uint32_t expected=(route>=3 || fresh)?raw[j]:0u;
                if (accepted[j]!=expected) return fail("applied packet disagrees with route policy",warp,tick,j);
                auto& stats=ports[j];
                if (!fresh) {
                    if (!id) ++stats.startup_or_zero;
                    else if (id==last[j]) ++stats.repeated;
                    else ++stats.stale;
                }
                if (fresh) last[j]=id;
                if (!accepted[j]) continue; // Uninitialized word (or filtered in deduplicating routes).
                const unsigned nbits=count_bits(bits);
                ++stats.applications;
                if (!seen[j][id]) {
                    seen[j][id]=1;
                    ++stats.unique;
                    stats.unique_nonempty+=bits!=0;
                    stats.unique_bits+=nbits;
                }
                masks[j]=bits;
                if (!bits) continue;
                ++stats.nonempty_applications;
                stats.applied_bits+=nbits;
                stats.differs_opposite+=raw[j]!=sample(src[1-j],id-1).sent;
                const auto& sent=sample(src[j],id-1);
                stats.cycle_low_sum+=rec.after_apply>sent.after_store ? rec.after_apply-sent.after_store : 0;
                stats.cycle_high_sum+=rec.after_apply-sent.before_store;
                // Receiver completions *before this apply* since the sender store.
                // Same-CTA clock64 timestamps; bound strict ordering even at equal cycle numbers.
                const auto first=ends[warp].begin(), stop=first+tick;
                const auto lo=stop-std::upper_bound(first,stop,sent.after_store);
                const auto hi=stop-std::lower_bound(first,stop,sent.before_store);
                stats.tick_low_sum+=lo; stats.tick_high_sum+=hi; stats.exact_tick_counts+=lo==hi;
            }
            uint32_t global_mask=0;
            const CtaRingTraceSample* observed=nullptr;
            if (global && warp_in_block==0) {
                const int b=warp/w,src=route==10 ? b : (b+blocks-1)%blocks;
                observed=remote+size_t(tick)*blocks+b;
                const uint32_t got=observed->received,id=got>>16;
                global_mask=got&0xffffu;
                global_sent_bits+=count_bits(observed->sent&0xffffu);
                if (observed->sent!=rec.sent || observed->before_store>observed->after_store || observed->after_store>observed->after_apply)
                    return fail("global gateway source packet or timer order",warp,tick);
                if ((route==10 && got!=observed->sent) || id>steps || (!id && got))
                    return fail("global gateway raw packet",warp,tick);
                if (id) {
                    const auto& publication=remote[size_t(id-1)*blocks+src];
                    if (publication.sent!=got || observed->after_apply<publication.before_store)
                        return fail("global packet source/time",warp,tick);
                    const auto bits=count_bits(global_mask);
                    ++global_port.applications;
                    global_port.applied_bits+=bits;
                    if (!remote_seen[id]) {
                        remote_seen[id]=1;++global_port.unique;global_port.unique_bits+=bits;
                    }
                    if (bits) {
                        global_link_seen[b]=1;
                        ++global_port.nonempty_applications;
                        other_sm+=observed->smid!=publication.smid;
                    }
                }
            }
            cpu.step(masks,ports,global_mask,&global_port);
            if (cpu.lane_pair(0)!=rec.applied_pair_lane0) return fail("per-tick lane0 voltage pair",warp,tick);
            if (observed && cpu.lane_pair(16)!=observed->applied_pair_lane16)
                return fail("per-tick global lane16 voltage pair",warp,tick);
        }
        std::vector<float> base_v;
        std::vector<uint32_t> base_s;
        hybrid_reference::simulate(t,c,e,int(steps),slab,base_v,base_s);
        for (int p=0; p<cpu.n; ++p) {
            const size_t idx=size_t(warp)*cpu.n+p;
            if (mixed_reference::bits(cpu.voltage[p])!=mixed_reference::bits(final_v[idx]) || cpu.spikes[p]!=final_s[idx]) {
                std::fprintf(stderr,"ring final mismatch warp=%d cell=%d: expected V=%.9g S=%u, got V=%.9g S=%u\n",
                             warp,p,cpu.voltage[p],cpu.spikes[p],final_v[idx],final_s[idx]);
                return false;
            }
            const bool dv=mixed_reference::bits(base_v[p])!=mixed_reference::bits(cpu.voltage[p]);
            const bool ds=base_s[p]!=cpu.spikes[p];
            changed_v+=dv; changed_s+=ds; changed_any+=dv||ds;
        }
    }
    const uint64_t sent=uint64_t(steps)*warps;
    if (global) {
        const auto& p=global_port;
        std::fprintf(stderr,"global_replay route=%d blocks=%d nonempty_links=%zu last_to_first=%d unique_bits=%llu "
                     "unseen_bits=%llu applied_bits=%llu repeats_bits=%llu nonempty_applications=%llu "
                     "different_SM_nonempty_applications=%llu immediate_state_changes=%llu immediate_spike_changes=%llu "
                     "published_masks=%llu distinct_masks_applied=%llu repeat_mask_applications=%llu "
                     "tagged_silence_applications=%llu initial_zero_applications=%llu\n",
                     route,blocks,size_t(std::count(global_link_seen.begin(),global_link_seen.end(),uint8_t(1))),
                     route!=10&&global_link_seen[0],(unsigned long long)p.unique_bits,(unsigned long long)(global_sent_bits-p.unique_bits),
                     (unsigned long long)p.applied_bits,(unsigned long long)(p.applied_bits-p.unique_bits),
                     (unsigned long long)p.nonempty_applications,(unsigned long long)other_sm,
                     (unsigned long long)p.direct_state_changes,(unsigned long long)p.direct_spike_changes,
                     (unsigned long long)blocks*steps,(unsigned long long)p.unique,
                     (unsigned long long)(p.applications-p.unique),(unsigned long long)(p.applications-p.nonempty_applications),
                     (unsigned long long)blocks*steps-(unsigned long long)p.applications);
    }
    std::fprintf(stderr,"ring_replay route=%d warps=%d ticks=%u final_cells=%llu changed_vs_isolated_v=%llu "
                 "changed_vs_isolated_spike=%llu changed_vs_isolated_any=%llu\n",route,warps,steps,
                 (unsigned long long)warps*(128*t+32*c),(unsigned long long)changed_v,
                 (unsigned long long)changed_s,(unsigned long long)changed_any);
    for (int j=0;j<2;++j) {
        const auto& d=ports[j];
        std::fprintf(stderr,"ring_port=%s sent=%llu accepted=%llu unaccepted_at_end=%llu sent_nonempty=%llu "
                     "accepted_nonempty=%llu sent_spike_bits=%llu accepted_spike_bits=%llu dropped_spike_bits_at_end=%llu "
                     "raw_zero=%llu raw_repeated=%llu raw_stale=%llu applications=%llu nonempty_applications=%llu "
                     "duplicates_applied=%llu applied_spike_bits=%llu repeated_spike_bits=%llu differs_from_opposite_at_id=%llu "
                     "immediate_state_changes=%llu immediate_spike_changes=%llu",j?"next":"prev",
                     (unsigned long long)sent,(unsigned long long)d.unique,(unsigned long long)(sent-d.unique),
                     (unsigned long long)sent_nonempty,(unsigned long long)d.unique_nonempty,(unsigned long long)sent_bits,
                     (unsigned long long)d.unique_bits,(unsigned long long)(sent_bits-d.unique_bits),
                     (unsigned long long)d.startup_or_zero,(unsigned long long)d.repeated,(unsigned long long)d.stale,
                     (unsigned long long)d.applications,(unsigned long long)d.nonempty_applications,
                     (unsigned long long)(d.applications-d.unique),(unsigned long long)d.applied_bits,
                     (unsigned long long)(d.applied_bits-d.unique_bits),
                     (unsigned long long)d.differs_opposite,(unsigned long long)d.direct_state_changes,
                     (unsigned long long)d.direct_spike_changes);
        if (d.nonempty_applications) {
            const double n=double(d.nonempty_applications);
            std::fprintf(stderr," store_to_after_apply_cycles_mean_bounds=[%.3f,%.3f] "
                         "receiver_completed_ticks_before_apply_mean_bounds=[%.3f,%.3f] exact_tick_bounds=%llu/%llu",
                         d.cycle_low_sum/n,d.cycle_high_sum/n,d.tick_low_sum/n,d.tick_high_sum/n,
                         (unsigned long long)d.exact_tick_counts,(unsigned long long)d.nonempty_applications);
        }
        std::fputc('\n',stderr);
    }
    return true;
}
