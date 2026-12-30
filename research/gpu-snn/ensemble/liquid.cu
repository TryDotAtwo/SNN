// SPDX-License-Identifier: Apache-2.0
// Ampere+ native PTX, one CTA per independent record and connected component.
// One warp holds one m16n8 output tile and 128 scalar LIF cells.
// Input/outputs in time-major order within records. Zero initial state.
#include <cuda_fp16.h>
__device__ unsigned pair16(float x, float y) {
    return unsigned(__half_as_ushort(__float2half_rn(x))) |
           (unsigned(__half_as_ushort(__float2half_rn(y))) << 16);
}
extern "C" __global__ void liquid(
    const float* input, const unsigned* weights, const float* injection,
    const float* threshold, const float* decay, const float* gains,
    unsigned* out, int ticks, int warps, int channels, int inputStride) {
    extern __shared__ unsigned ring[];
    int w = threadIdx.x / 32, lane = threadIdx.x % 32;
    int width = blockDim.x / 32, group = blockIdx.x % (warps / width);
    int record = blockIdx.x / (warps / width);
    int globalWarp = group * width + w, row = globalWarp * 32 + lane;
    unsigned a[4];
    float v[4]={}, u[4]={}, drive[4], limit[4], leak[4];
    float tensor[4]={}, scalar[4]={};
    #pragma unroll
    for(int k=0;k<4;k++){
        a[k]=weights[4*row+k];
        drive[k]=injection[4*row+k];
        limit[k]=threshold[4*row+k];
        leak[k]=decay[4*row+k];
    }
    float back=gains[0], local=gains[1], edge=gains[2];
    for(int t=0;t<ticks;t++){
        // Permute the C fragment into a column-major B in registers.
        unsigned b0=pair16(tensor[0],tensor[1]), b1=pair16(tensor[2],tensor[3]);
        float z[4]={};
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                     :"+f"(z[0]),"+f"(z[1]),"+f"(z[2]),"+f"(z[3])
                     :"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
        // A fixed number of contacts in every graph. Rewire one
        // scalar afferent per cell to the preceding warp in this component.
        unsigned mask=0;
        #pragma unroll
        for(int k=0;k<4;k++) mask |= unsigned(tensor[k])<<k;
        ring[threadIdx.x]=mask;
        __syncthreads();
        unsigned peer=ring[32*((w+width-1)%width)+(lane+1)%32];
        __syncthreads();
        unsigned spikes=0;
        #pragma unroll
        for(int k=0;k<4;k++){
            int ch=(4*row+k)%channels;
            float x=input[(size_t(record)*ticks+t)*inputStride+ch];
            float nextU=leak[k]*u[k]+local*tensor[k]+edge*((peer>>k)&1u);
            float nextV=leak[k]*v[k]+z[k]+back*scalar[k]+drive[k]*x;
            scalar[k]=nextU>=limit[k];
            tensor[k]=nextV>=limit[k];
            u[k]=scalar[k]?0.f:nextU;
            v[k]=tensor[k]?0.f:nextV;
            spikes|=(unsigned(tensor[k])<<k)|(unsigned(scalar[k])<<(k+4));
        }
        // Eight bit planes, each stores the spikes from all lanes.
        #pragma unroll
        for(int k=0;k<8;k++){
            unsigned plane=__ballot_sync(0xffffffff,(spikes>>k)&1u);
            if(lane==k) out[((size_t(record)*ticks+t)*warps+globalWarp)*8+k]=plane;
        }
    }
}
