// CPU-only deterministic schedule with missed publications and repeated raw reads.
// g++ -O2 -std=c++17 -I/usr/local/cuda/include tests/hybrid_ring_replay.cpp -o /tmp/test-ring-replay
#define FAST_LIF_LEAK 0.9131f
#include "../hybrid_ring_check.hpp"

namespace {
constexpr int tiles=1, groups=2, edges=2, w=4, blocks=2, warps=w*blocks, ticks=8, cells=192;

struct Example {
    std::vector<float> weights, voltage;
    std::vector<uint32_t> spiked;
    std::vector<RingTraceSample> trace;
    std::vector<CtaRingTraceSample> remote;

    explicit Example(int route)
        : weights(warps*hybrid_reference::weight_stride(tiles,groups,edges)),voltage(warps*cells),
          spiked(warps*cells),trace(ticks*warps),remote(route>=10?ticks*blocks:0) {
        std::array<unsigned,warps> tick{}, mailbox{};
        std::array<uint32_t,blocks> global_mail{};
        std::array<std::array<unsigned,2>,warps> last_read{};
        uint64_t now=100;
        // Each warp has its own tonic sender cell. All internal synapses and
        // all other biases are zero, so input propagation is easy to check.
        const int stride=hybrid_reference::weight_stride(tiles,groups,edges);
        std::array<float,warps> bias{};
        for (int g=0;g<warps;++g) {
            bias[g]=route==12 ? 0.625f : (route<=2 || route>=10 ? 1.125f : (g%w==0 ? 0.4375f : 0.f));
            weights[g*stride + 384 + 32*groups*edges + g]=bias[g];
        }
        std::vector<int> schedule;
        if (route>=10) {
            for(int t=0;t<ticks;++t) for(int g=0;g<warps;++g) schedule.push_back(g);
        } else if (route<=2) {
            for (int pair=0;pair<ticks/2;++pair) for (int g=0;g<warps;++g) schedule.insert(schedule.end(),2,g);
        } else {
            for (int b=0;b<warps;b+=w) {
                // Hold one real spike while its neighbor reads it four times.
                schedule.insert(schedule.end(),4,b); schedule.insert(schedule.end(),4,b+1);
                schedule.push_back(b); // A new, empty publication.
                schedule.insert(schedule.end(),4,b+1); schedule.insert(schedule.end(),3,b);
                for (int g=b+2;g<b+w;++g) schedule.insert(schedule.end(),ticks,g);
            }
        }
        for (int g:schedule) {
            const int off=cells*g;
            auto& r=trace[tick[g]*warps+g];
            r.before_store=now; r.after_store=now+2; r.after_apply=now+8; now+=10;
            uint32_t mask=0;
            for (int l=0;l<16;++l) mask |= spiked[off+128+l]<<l;
            r.sent=mailbox[g]=((1+tick[g])<<16)|mask;
            CtaRingTraceSample* gateway=nullptr;
            if (route>=10 && g%w==0) {
                const int b=g/w,src=route==10?b:(b+blocks-1)%blocks;
                gateway=&remote[tick[g]*blocks+b];
                gateway->sent=global_mail[b]=r.sent;
                gateway->received=global_mail[src];
                if (route==12) {
                    // The relay makes only two arrivals. Compute ticks continue
                    // with a held spike, then with a published silent sample.
                    const unsigned id=tick[g]<3 ? 0 : (tick[g]<6 ? 3 : 4);
                    gateway->received=id ? trace[(id-1)*warps+src*w].sent : 0;
                }
                gateway->smid=b;
                // This artificial trace uses a global clock, with a different scale than the local timer.
                gateway->before_store=3*r.before_store;
                gateway->after_store=3*r.after_store;
                gateway->after_apply=3*r.after_apply;
            }
            const int block=(g/w)*w;
            const int prev=route==1 ? g : block+(g%w+w-1)%w;
            const int next=route==1 ? g : block+(g%w+1)%w;
            r.raw_prev=mailbox[prev]; r.raw_next=mailbox[next];
            // A latest-value consumer need only compare identifiers in this
            // serial monotone schedule; equal means no new publication.
            auto poll=[&](uint32_t packet,int port){
                if (route>=3) return packet;
                const unsigned id=packet>>16;
                if (id==last_read[g][port]) return 0u;
                last_read[g][port]=id; return packet;
            };
            r.accepted_prev=poll(r.raw_prev,0); r.accepted_next=poll(r.raw_next,1);
            for (int i=0;i<64;++i) {
                const unsigned lane=i%32;
                const uint32_t input=(i<32?r.accepted_prev:r.accepted_next)&0xffffu;
                const bool remote_input=gateway && i>=16 && i<32 && ((gateway->received>>(i-16))&1u);
                const float drive=(i==g?bias[g]:0.f) + (((input>>lane)&1u) || remote_input ? .5f : 0.f);
                const int p=off+128+i;
                const float u=fast_reference::half_fma(0.9130859375f,voltage[p],drive);
                spiked[p]=u>=1.f; voltage[p]=spiked[p]?0.f:u;
            }
            r.applied_pair_lane0=hybrid_ring_reference::half_bits(voltage[off+128]) |
                                    (hybrid_ring_reference::half_bits(voltage[off+160])<<16);
            if (gateway) gateway->applied_pair_lane16=hybrid_ring_reference::half_bits(voltage[off+144]) |
                                    (hybrid_ring_reference::half_bits(voltage[off+176])<<16);
            ++tick[g];
        }
    }
    bool verify(int route) const {
        return hybrid_ring_replay(tiles,groups,edges,route,w,blocks,ticks,weights.data(),
                                  voltage.data(),spiked.data(),trace.data(),remote.empty()?nullptr:remote.data());
    }
};
} // namespace

int main() {
    // One shot and sustained fallback for the production wiring diagnostic.
    // Even arbitrary repeats on all port bits must not create new emitters.
    for (bool sustained : {false,true}) {
        const auto weights=hybrid_ring_reference::marker_weights(tiles,groups,edges,w,blocks,sustained);
        std::array<hybrid_ring_reference::Port,2> ports{};
        for (int warp=0;warp<warps;++warp) {
            hybrid_ring_reference::Replay state(tiles,groups,edges,weights.data()+
                                  size_t(warp)*hybrid_reference::weight_stride(tiles,groups,edges));
            for (int step=0;step<ticks;++step) {
                const uint32_t expected=(step==1 || (sustained && step>0)) ? 1u<<((warp%w)%16) : 0u;
                if (state.output_mask()!=expected) return 15;
                state.step({step%3==2?0u:0xffffu,0xffffu},ports);
            }
        }
    }
    if (!Example(1).verify(1)) return 1;
    Example ring(2);
    if (!ring.verify(2)) return 2;
    auto wrong=ring;
    wrong.trace[1].raw_prev^=1;
    if (wrong.verify(2)) return 3;
    wrong=ring;
    const auto repeat=std::find_if(wrong.trace.begin(),wrong.trace.end(),[](const RingTraceSample& r){
        return r.raw_prev && !r.accepted_prev;
    });
    if (repeat==wrong.trace.end()) return 4;
    repeat->accepted_prev=repeat->raw_prev;
    if (wrong.verify(2)) return 5;
    wrong=ring; wrong.trace[warps+1].applied_pair_lane0^=1;
    if (wrong.verify(2)) return 6;
    wrong=ring; wrong.voltage[555]=42.f;
    if (wrong.verify(2)) return 7;
    Example latest(3);
    if (!latest.verify(3) || !latest.verify(4) || !latest.verify(5) || !latest.verify(9)) return 8;
    const auto held=latest.trace[1].raw_prev;
    if ((held&0xffffu)!=1) return 9;
    for (unsigned t=0;t<4;++t) if (latest.trace[t*warps+1].accepted_prev!=held) return 10;
    const auto& blank=latest.trace[4*warps+1];
    if ((blank.raw_prev>>16)<=(held>>16) || (blank.raw_prev&0xffffu) || blank.accepted_prev!=blank.raw_prev) return 11;
    // Four consecutive +0.5 inputs yield V=.5, .95654..., reset, .5. Next tick adds zero.
    if ((latest.trace[3*warps+1].applied_pair_lane0&0xffffu)!=hybrid_ring_reference::half_bits(.5f) ||
        (blank.applied_pair_lane0&0xffffu)!=hybrid_ring_reference::half_bits(.45654296875f)) return 12;
    wrong=latest; wrong.trace[warps+1].accepted_prev=0;
    if (wrong.verify(3)) return 13;
    wrong=latest; wrong.trace[4*warps+1].accepted_prev=held;
    if (wrong.verify(4)) return 14;
    if (!Example(10).verify(10)) return 16;
    Example global(11);
    if (!global.verify(11)) return 17;
    wrong=global;
    auto& r=wrong.remote[3*blocks];
    if (r.received==r.sent) return 18;
    r.received=r.sent; // CTA0 must consume the last CTA, not itself.
    if (wrong.verify(11)) return 19;
    wrong=global; wrong.remote[3*blocks].applied_pair_lane16^=1u;
    if (wrong.verify(11)) return 20;
    Example relay(12);
    if (!relay.verify(12)) return 21;
    const uint32_t held_remote=relay.remote[3*blocks].received;
    if ((held_remote>>16)!=3 || !(held_remote&0xffffu)) return 22;
    for (int tick=4;tick<=5;++tick) if (relay.remote[tick*blocks].received!=held_remote) return 23;
    if (relay.remote[6*blocks].received!=(4u<<16)) return 24;
    wrong=relay;
    wrong.remote[6*blocks].received=held_remote; // A stale bit would spuriously drive this update.
    if (wrong.verify(12)) return 25;
    std::puts("all nine traced routes passed; local and relay repeat/clear and global wrap verified; nine corruptions rejected");
    return 0;
}
