#include "hybrid_ring_config.cuh"
#include "hybrid_ring_check.hpp"
#include "hybrid_global_diagnostics.cuh"

extern "C" const void* hybrid_ring_fast_trace();
namespace hybrid_ring {
size_t mode_bytes(int mode,int w);
bool legal_width(int mode,int w);
}

namespace {
using namespace hybrid_ring;
using warp_bench::cuda_check;
constexpr int blocks=2;

const void* diagnostic_kernel(int mode) {
    switch (mode) {
    case 1: return (const void*) ring_trace_kernel<1,tiles,groups,inputs>;
    case 2: return (const void*) ring_trace_kernel<2,tiles,groups,inputs>;
    case 3: return (const void*) ring_trace_kernel<3,tiles,groups,inputs>;
    case 4: return (const void*) ring_trace_kernel<4,tiles,groups,inputs>;
    case 5: return (const void*) ring_trace_kernel<5,tiles,groups,inputs>;
    case 9: return hybrid_ring_fast_trace();
    default: return nullptr;
    }
}

struct State {
    std::vector<float> v;
    std::vector<uint32_t> s;
    explicit State(size_t n):v(n),s(n) {}
};

struct Differences { size_t voltage=0, spikes=0; };

Differences compare(const State& a,const State& b) {
    Differences d;
    for(size_t i=0;i<a.s.size();++i) {
        d.voltage+=mixed_reference::bits(a.v[i])!=mixed_reference::bits(b.v[i]);
        d.spikes+=a.s[i]!=b.s[i];
    }
    return d;
}

struct Diagnostic {
    int w,warps;
    size_t n;
    warp_bench::Outputs& device_out;
    RingTraceSample* device_trace=nullptr;
    size_t trace_capacity=0;
    std::vector<RingTraceSample> trace;

    explicit Diagnostic(int width):w(width),warps(blocks*width),n(size_t(warps)*cells),
        device_out(warp_bench::runner().output) { device_out.reserve(n); }
    ~Diagnostic() { if (device_trace) CUDA(cudaFree(device_trace)); }

    bool run(int mode,float* weights,unsigned ticks,bool traced,State& output) {
        const void* fn=traced?diagnostic_kernel(mode):production_kernel(mode);
        const size_t smem=mode_bytes(mode,w);
        if (!fn || !warp_bench::config(fn,w,smem).blocks_per_sm) {
            std::fprintf(stderr,"cannot launch diagnostic mode=%d W=%d trace=%d\n",mode,w,int(traced));
            return false;
        }
        CUDA(cudaMemset(device_out.voltage,0xff,n*sizeof(float)));
        CUDA(cudaMemset(device_out.spikes,0xff,n*sizeof(uint32_t)));
        if (traced) {
            trace.resize(size_t(warps)*ticks);
            if (trace_capacity<trace.size()) {
                CUDA(cudaFree(device_trace));
                CUDA(cudaMalloc(&device_trace,trace.size()*sizeof(*device_trace)));
                trace_capacity=trace.size();
            }
            CUDA(cudaMemset(device_trace,0xff,trace.size()*sizeof(*device_trace)));
        }
        // CUDA copies only the actual kernel's arguments (4 production, 5 traced).
        void* args[]{&weights,&device_out.voltage,&device_out.spikes,&ticks,&device_trace};
        CUDA(cudaLaunchKernel(fn,dim3(blocks),dim3(w*32),args,smem,nullptr));
        CUDA(cudaMemcpy(output.v.data(),device_out.voltage,n*sizeof(float),cudaMemcpyDeviceToHost));
        CUDA(cudaMemcpy(output.s.data(),device_out.spikes,n*sizeof(uint32_t),cudaMemcpyDeviceToHost));
        if (traced) CUDA(cudaMemcpy(trace.data(),device_trace,trace.size()*sizeof(*device_trace),cudaMemcpyDeviceToHost));
        for(size_t i=0;i<n;++i) if (!std::isfinite(output.v[i]) || output.s[i]>1u) {
            std::fprintf(stderr,"invalid/unwritten output mode=%d trace=%d neuron=%zu\n",mode,int(traced),i);
            return false;
        }
        return true;
    }
    bool replay(int mode,unsigned ticks,const float* weights,const State& output) const {
        return hybrid_ring_replay(tiles,groups,inputs,mode,w,blocks,ticks,weights,output.v.data(),output.s.data(),trace.data());
    }
};

// Production is asynchronous. Its output need not equal a separate traced
// launch, so plant a one-shot signal that can affect only two known cells per
// receiving warp. Exact trace replay verifies observed held/cleared inputs.
bool marker_check(Diagnostic& d,int mode,bool sustained,size_t& changed) {
    constexpr unsigned ticks=8;
    auto weights=hybrid_ring_reference::marker_weights(tiles,groups,inputs,d.w,blocks,sustained);
    float* device=nullptr;
    CUDA(cudaMalloc(&device,weights.size()*sizeof(float)));
    CUDA(cudaMemcpy(device,weights.data(),weights.size()*sizeof(float),cudaMemcpyHostToDevice));
    State baseline(d.n), result(d.n);
    bool ok=d.run(0,device,ticks,false,baseline) &&
        hybrid_add_check_oracle(tiles,groups,inputs,d.warps,ticks,0,weights.data(),baseline.v.data(),baseline.s.data());
    if (ok && !sustained) {
        ok=d.run(mode,device,ticks,true,result) && d.replay(mode,ticks,weights.data(),result);
        if (ok) for (unsigned tick=0;tick<ticks;++tick) for (int warp=0;warp<d.warps;++warp) {
            const uint32_t expected=tick==1 ? 1u<<((warp%d.w)%16) : 0u;
            if ((d.trace[size_t(tick)*d.warps+warp].sent&0xffffu)!=expected) ok=false;
        }
        if (!ok) std::fprintf(stderr,"one-shot trace failed mode=%d\n",mode);
    }
    if (ok) ok=d.run(mode,device,ticks,false,result);
    changed=0;
    if (ok) for (int warp=0;warp<d.warps;++warp) {
        const int g=warp%d.w;
        const int target_prev=tiles*128+((g+d.w-1)%d.w)%16;
        const int target_next=tiles*128+32+((g+1)%d.w)%16;
        for (int p=0;p<cells;++p) {
            const size_t i=size_t(warp)*cells+p;
            const bool dv=mixed_reference::bits(result.v[i])!=mixed_reference::bits(baseline.v[i]);
            if (result.s[i]!=baseline.s[i] || (dv && p!=target_prev && p!=target_next) ||
                (dv && (result.v[i]-baseline.v[i])*float(HYBRID_RING_WEIGHT)<0)) {
                std::fprintf(stderr,"marker misroute mode=%d warp=%d p=%d allowed=%d,%d\n",mode,warp,p,target_prev,target_next);
                ok=false;break;
            }
            changed+=dv;
        }
        if (!ok) break;
    }
    CUDA(cudaFree(device));
    std::fprintf(stderr,"production_marker mode=%d sustained=%d source_lanes=1 ticks=%u changed_allowed_cells=%zu ok=%d\n",
                 mode,int(sustained),ticks,changed,int(ok));
    return ok;
}
}

extern "C" int ring_check_modes(int w,unsigned ticks,uint32_t seed,uint32_t modes) {
    if (!modes || modes>=(1u<<13) || !ticks || ticks>max_ticks) return 2;
    for (int mode=0;mode<=12;++mode) if ((modes&(1u<<mode)) && !legal_width(mode,w)) return 2;
    for (int mode:{10,11,12}) if ((modes&(1u<<mode)) && !hybrid_global_diagnostic::check(mode,w,ticks,seed)) return 3;
    if (!(modes&((1u<<10)-1))) return 0;
    Diagnostic d(w);
    auto& weights=warp_bench::runner().weights[{tiles,groups,inputs}];
    weights.prepare(d.warps,seed,[](int nw,uint32_t s){return hybrid_add_weights(tiles,groups,inputs,nw,s);});
    State baseline(d.n), result(d.n), traced(d.n), self(d.n);
    if (!d.run(0,weights.device,ticks,false,baseline) || !hybrid_add_check_oracle(tiles,groups,inputs,d.warps,ticks,seed,
                weights.host.data(),baseline.v.data(),baseline.s.data())) return 3;
    bool have_self=false;
    for (int mode=1;mode<=9;++mode) {
        if (!(modes&(1u<<mode))) continue;
        if (diagnostic_kernel(mode) && (!d.run(mode,weights.device,ticks,true,traced) || !d.replay(mode,ticks,weights.host.data(),traced))) return 3;
        if (!d.run(mode,weights.device,ticks,false,result)) return 3;
        if (mode==1) {self=result;have_self=true;}
        if (mode==8 && !have_self && !d.run(1,weights.device,ticks,false,self)) return 3;
        const Differences baseline_diff=compare(result,baseline);
        const Differences diff=mode==1 ? compare(result,traced) : mode==8 ? compare(result,self) : baseline_diff;
        const bool exact=mode==1 || mode==6 || mode==7 || mode==8;
        std::fprintf(stderr,"production route=%d warps=%d ticks=%u cells=%zu changed_voltage=%zu changed_last_spike=%zu"
                     " reference=%s reference_voltage_diff=%zu reference_spike_diff=%zu exact_required=%d\n",
                     mode,d.warps,ticks,d.n,baseline_diff.voltage,baseline_diff.spikes,
                     mode==1?"trace":mode==8?"self":"baseline",diff.voltage,diff.spikes,int(exact));
        if (exact && (diff.voltage || diff.spikes)) return 3;
        if (mode==5 || mode==9) {
            size_t once=0;
            if (!marker_check(d,mode,false,once)) return 3;
            if (!once) { // One-shot loss is allowed. Keep an active marker to test production wiring.
                size_t steady=0;
                if (!marker_check(d,mode,true,steady) || !steady) return 3;
            }
        }
    }
    return 0;
}

// Preserve the original public C ABI and its original diagnostic suite.
extern "C" int ring_check(int w,unsigned ticks,uint32_t seed) {
    return ring_check_modes(w,ticks,seed,(1u<<5)-1);
}
