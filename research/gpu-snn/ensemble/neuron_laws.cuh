// SPDX-License-Identifier: Apache-2.0
#pragma once
// Identical open/closed current conventions in the training and serving kernels.
// An open record has already passed the batched projection. In a feedback loop
// only the current 32 tanh values exist, one in each lane.
namespace cell_law {
constexpr unsigned full=0xffffffffu;
using P=__half2;
__device__ __forceinline__ float row(float x,const float *mix,int width,int index){
    float y=0.f;
    #pragma unroll 1
    for(int i=0;i<32;++i){
        float a=__shfl_sync(full,x,i);
        y=fmaf(a,mix[i*width+index],y);
    }
    return y;
}
template<bool Closed>
struct Input {
    const float *x,*mix;
    int banks,lane;
    float value;
    P common,first,second,bias;
    __device__ __forceinline__ void start(const float *data,const float *m,int n,
                                           size_t tick,int l,float now,float feedback){
        lane=l;banks=n;mix=m;value=now;
        x=Closed?data:data+tick*32*n;
        bias=__float2half2_rn(feedback);
        if(n==1){
            float a=Closed?(m?row(now,m,32,l):now):x[l];
            common=__hadd2(bias,__floats2half2_rn(a,-a));
        }else if(n==4){
            first=pair(0);second=pair(1);
        }
    }
    __device__ __forceinline__ P pair(int h)const{
        int k=64*h+lane;
        float a=Closed?row(value,mix,banks*32,k):x[k];
        float b=Closed?row(value,mix,banks*32,k+32):x[k+32];
        return __hadd2(bias,__floats2half2_rn(a,-b));
    }
    __device__ __forceinline__ P get(int h)const{
        if(banks==1)return common;
        if(banks==4)return (h&1)?second:first;
        return pair(h);
    }
};
} // namespace cell_law
