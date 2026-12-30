// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <cuda_fp16.h>
#include <cooperative_groups.h>
#include <cstdint>

namespace ensemble {
constexpr unsigned full = 0xffffffffu;
using Word = unsigned;
using Time = unsigned long long;
using Ready = cuda::atomic_ref<unsigned,cuda::thread_scope_device>;
__device__ inline Time now(){
    Time t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__device__ inline Word sm(){
    Word id;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(id));
    return id;
}

// Layout shared with the host. A use of page memory is explicit and billed.
struct Job {
    const float* weights;
    const Word* plan;
    Word* boxes;
    float* voltage;
    Word* spikes;
    const float* input;        // [N,T,32], differential current
    const float* filters;      // [W] EMA coefficient, null for common view
    const Word* signs;         // one random spatial projection per warp
    const Word* assignment;    // learned command index per specialist
    const Word* address;       // optional late query at the upper level
    float* message;            // [N,S,W], signed spike counts only
    const float* syn;          // [33,32] trained input weights + bias
    float* hidden;             // [N,S,32] spike traces
    Word* commands;            // [N,S] packets
    const Word* replay;        // [S] commands from an independent input
    Word* state;               // exact half2 checkpoint in the paged path
    Word* location;            // hardware SM actually observed per CTA
    Word* ready;               // [N] producer counts
    Time* timing;              // [N,3] producer start, publication, decision
    Word* audit;               // service progress
    const float* decoder;      // [33,K]
    float* answer;             // [N,S,K]
    int n,t,w,b,width,emit,slots,interval,loop,classes,step,query_tick,first;
    float leak;
};

struct Neurons { float v=0, last=0, trace=0; };

// Cumulative input into lane d is sum(message[d::32]). Each destination
// reads all 32 such sums by shuffles. Hidden recurrent spikes move one
// lane per upper tick, with membrane reset and a decaying spike trace.
__device__ inline unsigned upper(const Job& j, int r, int s, Neurons& h) {
    const unsigned lane = threadIdx.x&31;
    const size_t index = size_t(r)*j.slots+s;
    const float* x=j.message+index*j.w;
    float z=0;
    for(int i=lane; i<j.w; i+=32) z+=x[i];
    float a=j.syn[1024+lane];
    #pragma unroll
    for(int d=0;d<32;++d)
        a=fmaf(__shfl_sync(full,z,d),j.syn[32*d+lane],a);
    const float old=__shfl_sync(full,h.last,(lane+31u)&31u);
    h.v=fmaf(j.leak,h.v,a+(1-j.leak)*old);
    h.last=float(h.v>=1.f);
    if(h.last) h.v=0;
    h.trace=fmaf(j.leak,h.trace,h.last);
    if(j.hidden) j.hidden[index*32+lane]=h.trace;
    unsigned command=__ballot_sync(full,h.last!=0.f);
    if(j.address && (s+1)*j.emit>=j.query_tick) command=j.address[r];
    if(!lane && j.commands) j.commands[index]=command;
    return command;
}

__device__ inline void decode(const Job& j, int r, int s, const Neurons& h){
    if(!j.decoder) return;
    const unsigned lane=threadIdx.x&31;
    const size_t index=size_t(r)*j.slots+s;
    for(int k=0;k<j.classes;k+=32){
        int c=k+lane;
        float a=c<j.classes ? j.decoder[32*j.classes+c] : 0;
        #pragma unroll
        for(int i=0;i<32;++i){
            float feature=__shfl_sync(full,h.trace,i);
            if(c<j.classes) a=fmaf(feature,j.decoder[i*j.classes+c],a);
        }
        if(c<j.classes) j.answer[index*j.classes+c]=a;
    }
}
} // namespace ensemble
