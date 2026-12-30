// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_fp16.h>

// One logical warp always owns one 16x8 C fragment and its 128 partners.
// Total warps, ring width and physical CTA width are distinct quantities.
struct Tile {
    unsigned a[4];
    float v[4],u[4],tensor[4],scalar[4],drive[4],limit[4],leak[4];
    float back,local,edge;
    __device__ __forceinline__ void init(int row, const unsigned* weights,
            const float* injection,const float* threshold,const float* decay,const float* gains){
        #pragma unroll
        for(int k=0;k<4;k++){
            a[k]=weights[row*4+k];
            drive[k]=injection[row*4+k];
            limit[k]=threshold[row*4+k];
            leak[k]=decay[row*4+k];
            v[k]=u[k]=tensor[k]=scalar[k]=0;
        }
        back=gains[0]; local=gains[1]; edge=gains[2];
    }
    __device__ static __forceinline__ unsigned pair16(float x,float y){
        return unsigned(__half_as_ushort(__float2half_rn(x))) |
               (unsigned(__half_as_ushort(__float2half_rn(y)))<<16);
    }
    __device__ __forceinline__ unsigned step(float x,int width,unsigned* ring,
             const float* extra=nullptr){
        unsigned b0=pair16(tensor[0],tensor[1]),b1=pair16(tensor[2],tensor[3]);
        float z[4]={};
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                     :"+f"(z[0]),"+f"(z[1]),"+f"(z[2]),"+f"(z[3])
                     :"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
        unsigned mask=0;
        #pragma unroll
        for(int k=0;k<4;k++) mask|=unsigned(tensor[k])<<k;
        int lane=threadIdx.x%32,w=threadIdx.x/32;
        unsigned peer;
        if(width==1){
            peer=__shfl_sync(0xffffffff,mask,(lane+1)%32);
        }else{
            ring[threadIdx.x]=mask;
            __syncthreads();
            int source=(w/width)*width+(w+width-1)%width;
            peer=ring[source*32+(lane+1)%32];
            __syncthreads();
        }
        unsigned spikes=0;
        #pragma unroll
        for(int k=0;k<4;k++){
            float nu=leak[k]*u[k]+local*tensor[k]+edge*((peer>>k)&1u);
            float nv=leak[k]*v[k]+z[k]+back*scalar[k]+drive[k]*x;
            if(extra) nv+=extra[k];
            scalar[k]=nu>=limit[k]; tensor[k]=nv>=limit[k];
            u[k]=scalar[k]?0.f:nu; v[k]=tensor[k]?0.f:nv;
            spikes|=unsigned(tensor[k])<<k|unsigned(scalar[k])<<(k+4);
        }
        return spikes;
    }
    __device__ static __forceinline__ void publish(unsigned spikes, unsigned* dst){
        #pragma unroll
        for(int k=0;k<8;k++){
            unsigned plane=__ballot_sync(0xffffffff,(spikes>>k)&1u);
            if((threadIdx.x&31)==k) dst[k]=plane;
        }
    }
};
