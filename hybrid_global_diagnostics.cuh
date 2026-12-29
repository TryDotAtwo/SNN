#pragma once

#include "hybrid_ring_config.cuh"
#include "hybrid_ring_check.hpp"
#include "hybrid_cta_layout.hpp"

extern "C" const void* hybrid_global_production(int);
extern "C" const void* hybrid_global_trace(int);

namespace hybrid_global_diagnostic {
using namespace hybrid_ring;
using warp_bench::cuda_check;

template<class T> struct Buffer {
    T* p=nullptr;
    explicit Buffer(size_t n) {if(n) CUDA(cudaMalloc(&p,n*sizeof(T)));}
    ~Buffer() {if (p) CUDA(cudaFree(p));}
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
};

inline int capacity(int route,int w,bool traced) {
    const void* fn=traced?hybrid_global_trace(route):hybrid_global_production(route);
    const size_t smem=mode_bytes(route,w);
    const auto cfg=warp_bench::config(fn,w,smem);
    return cfg.sms*cfg.blocks_per_sm;
}

struct Snapshot {
    std::vector<float> voltage;
    std::vector<uint32_t> spikes,mailboxes;
    std::vector<RingTraceSample> local;
    std::vector<CtaRingTraceSample> remote;
};

inline bool run(int route,int w,int blocks,unsigned steps,const std::vector<float>& weights,bool traced,Snapshot& s) {
    if (blocks>capacity(route,w,traced) || blocks<(route==10?1:2)) return false;
    const size_t warps=size_t(compute_warps(route,w))*blocks,n=warps*cells;
    s.voltage.resize(n);s.spikes.resize(n);s.mailboxes.resize(blocks);
    s.local.resize(traced?size_t(steps)*warps:0);s.remote.resize(traced?size_t(steps)*blocks:0);
    Buffer<float> dw(weights.size()),dv(n);
    Buffer<uint32_t> ds(n),boxes(hybrid_cta::word_offset(blocks));
    Buffer<RingTraceSample> local(s.local.size());
    Buffer<CtaRingTraceSample> remote(s.remote.size());
    CUDA(cudaMemcpy(dw.p,weights.data(),weights.size()*sizeof(float),cudaMemcpyHostToDevice));
    CUDA(cudaMemsetAsync(boxes.p,0,hybrid_cta::allocation_bytes(blocks),nullptr));
    CUDA(cudaMemset(dv.p,0xff,n*sizeof(float)));CUDA(cudaMemset(ds.p,0xff,n*sizeof(uint32_t)));
    if (traced) {
        CUDA(cudaMemset(local.p,0xff,s.local.size()*sizeof(*local.p)));
        CUDA(cudaMemset(remote.p,0xff,s.remote.size()*sizeof(*remote.p)));
    }
    void* args[]={&dw.p,&dv.p,&ds.p,&steps,&boxes.p,&local.p,&remote.p};
    const void* fn=traced?hybrid_global_trace(route):hybrid_global_production(route);
    const size_t smem=mode_bytes(route,w);
    if(global_launch_type()==1) CUDA(cudaLaunchCooperativeKernel(fn,blocks,w*32,args,smem,nullptr));
    else CUDA(cudaLaunchKernel(fn,blocks,w*32,args,smem,nullptr));
    CUDA(cudaMemcpy(s.voltage.data(),dv.p,n*sizeof(float),cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(s.spikes.data(),ds.p,n*sizeof(uint32_t),cudaMemcpyDeviceToHost));
    // Each CTA owns the first word of a padded row. Observations remain compact on the CPU.
    CUDA(cudaMemcpy2D(s.mailboxes.data(),sizeof(uint32_t),boxes.p,hybrid_cta::stride_bytes,
                      sizeof(uint32_t),blocks,cudaMemcpyDeviceToHost));
    if (traced) {
        CUDA(cudaMemcpy(s.local.data(),local.p,s.local.size()*sizeof(*local.p),cudaMemcpyDeviceToHost));
        CUDA(cudaMemcpy(s.remote.data(),remote.p,s.remote.size()*sizeof(*remote.p),cudaMemcpyDeviceToHost));
    }
    return true;
}

// Every gateway emits one stable code from its first completed LIF step on.
// Complements give every CTA six active lanes, and any two CTA codes differ.
inline unsigned signature(int b,bool complement) {
    const unsigned id=unsigned(b+1);
    return (id | (((~id)&63u)<<8)) ^ (complement ? 0xffffu : 0u);
}

inline std::vector<float> signatures(int w,int blocks,float sink_bias,bool complement) {
    const int stride=hybrid_reference::weight_stride(tiles,groups,inputs);
    std::vector<float> weights(size_t(blocks)*w*stride);
    for (int warp=0;warp<blocks*w;++warp) {
        float* bias=weights.data()+size_t(warp)*stride+fast_reference::weight_stride(tiles,1)+32*groups*inputs;
        std::fill_n(bias,groups*32,sink_bias);
        if(warp%w==0) for(int lane=0;lane<16;++lane)
            if(signature(warp/w,complement)&(1u<<lane)) bias[lane]=1.f-sink_bias;
    }
    return weights;
}

inline bool decode(const Snapshot& s,int w,int blocks,unsigned ticks,int route,float sink_bias,bool complement,
                   std::vector<bool>& seen) {
    float quiet=0.f;
    const float leak=fast_reference::half_round(FAST_LIF_LEAK);
    for(unsigned t=0;t<ticks;++t) quiet=fast_reference::half_fma(leak,quiet,sink_bias);
    int observed=0;
    for(int b=0;b<blocks;++b) {
        const unsigned own=signature(b,complement), want=signature(route==10?b:(b+blocks-1)%blocks,complement);
        if (s.mailboxes[b]!=own && !(route==12 && s.mailboxes[b]==0))
            return hybrid_ring_reference::fail("production final CTA mailbox",b*w,ticks);
        unsigned got=0;
        float decoded_value=0.f;
        for(int j=0;j<w;++j) for(int p=0;p<cells;++p) {
            const size_t idx=(size_t(b)*w+j)*cells+p;
            const int cuda_pos=p-128*tiles,group=cuda_pos>=0?cuda_pos/32:-1,lane=p%32;
            const bool source=j==0 && group==0 && lane<16 && (own&(1u<<lane));
            const float expected=group<0 || source ? 0.f : quiet;
            if (!std::isfinite(s.voltage[idx]) || s.spikes[idx]!=unsigned(source))
                return hybrid_ring_reference::fail("production marker unfixed spike",b*w+j,ticks);
            if (mixed_reference::bits(s.voltage[idx])==mixed_reference::bits(expected)) continue;
            const bool gate=j==0 && group==0 && lane>=16;
            const bool neighbor=lane<16 && (own&(1u<<lane)) &&
                                ((group==0 && (j+w-1)%w==0) || (group==1 && (j+1)%w==0));
            if ((!gate && !neighbor) || source || (s.voltage[idx]-expected)*float(HYBRID_RING_WEIGHT)<=0.f)
                return hybrid_ring_reference::fail("production marker unexpected target/sign",b*w+j,ticks);
            if (gate) {
                if (got && s.voltage[idx]!=decoded_value) return hybrid_ring_reference::fail("partial CTA mailbox update",b*w,ticks);
                got|=1u<<(lane-16); decoded_value=s.voltage[idx];
            }
        }
        if (got && got!=want) {
            std::fprintf(stderr,"global marker mismatch route=%d CTA=%d want=%04x got=%04x\n",route,b,want,got);
            return false;
        }
        if (got) {seen[b]=true;++observed;}
    }
    std::fprintf(stderr,"global_production_marker route=%d blocks=%d W=%d ticks=%u cells=%d links_this_run=%d/%d "
                 "links_seen=%zu/%d last_to_first_seen=%d compute_W=%d complementary=%d\n",
                 route,blocks,w+(route==12),ticks,blocks*w*cells,observed,blocks,
                 size_t(std::count(seen.begin(),seen.end(),true)),blocks,int(route!=10 && seen[0]),w,int(complement));
    return true;
}

inline bool check(int route,int w,unsigned ticks,uint32_t seed) {
    const int large=std::min(40,capacity(route,w,false)), small=std::min(3,capacity(route,w,true));
    if (large<(route==10?1:2) || small<(route==10?1:2)) return false;
    const int compute=compute_warps(route,w);
    std::fprintf(stderr,"global_check_layout route=%d physical_W=%d computational_W=%d mailbox_stride_bytes=%zu marker_mailbox_bytes=%zu\n",
                 route,w,compute,hybrid_cta::stride_bytes,hybrid_cta::allocation_bytes(large));
    Snapshot s;
    {
        const auto weights=hybrid_add_weights(tiles,groups,inputs,small*compute,seed);
        if (!run(route,w,small,ticks,weights,true,s) ||
            !hybrid_ring_replay(tiles,groups,inputs,route,compute,small,ticks,weights.data(),s.voltage.data(),s.spikes.data(),
                                s.local.data(),s.remote.data())) return false;
        for(int b=0;b<small;++b) {
            const unsigned packet=s.mailboxes[b],tag=packet>>16;
            if (route==12 && packet==0) continue;
            if (tag==0 || tag>ticks || s.remote[size_t(tag-1)*small+b].sent!=packet ||
                (route!=12 && tag!=ticks))
                return hybrid_ring_reference::fail("final mailbox outside sender history",b*compute,ticks);
        }
    }
    const float sink_bias=fast_reference::half_round(-std::abs(float(HYBRID_RING_WEIGHT))-0.125f);
    for (int pattern=0;pattern<(route==12 ? 2 : 1);++pattern) {
        const auto weights=signatures(compute,large,sink_bias,pattern!=0);
        std::vector<bool> seen(large,false);
        for(unsigned duration:{64u,512u,4096u}) {
            if(!run(route,w,large,duration,weights,false,s) ||
               !decode(s,compute,large,duration,route,sink_bias,pattern!=0,seen)) return false;
            if(std::all_of(seen.begin(),seen.end(),[](bool x){return x;})) break;
        }
        if(std::find(seen.begin(),seen.end(),false)!=seen.end()) {
            std::fprintf(stderr,"global production marker coverage incomplete after three launches\n");
            return false;
        }
    }
    return true;
}
} // namespace hybrid_global_diagnostic
