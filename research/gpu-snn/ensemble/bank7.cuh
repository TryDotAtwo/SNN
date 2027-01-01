// SPDX-License-Identifier: Apache-2.0
namespace resident {
constexpr int bytes7=J*32*(sizeof(uint2)+ADAPTIVE_CURRENT*sizeof(uint4))+AMPLITUDE*A*32*sizeof(unsigned);
template<bool Cached>
__global__ void bank(const Job *jobs,const Packed *pool,int width,int link){
    constexpr int Kind=SINGLE_JOB==4?COUNT:BITS;
    constexpr bool bare=false,literal=false,final_state=false,team=false;
    constexpr bool adaptive=ADAPTIVE_CURRENT,use_amplitude=AMPLITUDE;
    constexpr int order[]={CELL_ORDER};
    int l=lane(),u=threadIdx.x/32,r=blockIdx.y;
    int e=blockIdx.x*width+u;
    Job j=jobs[e];
    const Packed *p=pool+e;
    extern __shared__ uint4 scratch7[];
    auto joint=scratch7+(Cached?u*bytes7/16:0);
    auto dyn=reinterpret_cast<uint2*>(joint+ADAPTIVE_CURRENT*J*32);
    auto amp=reinterpret_cast<unsigned*>(dyn+J*32);
    if constexpr(Cached){
        for(int s=0;s<J;s++){
            int i=s*32+l;
            dyn[i]=p->lt[s][l];
#if ADAPTIVE_CURRENT
            joint[i]=make_uint4(pack_half2(p->kinetics[0][s][l]),pack_half2(p->kinetics[1][s][l]),
                                pack_half2(p->kinetics[2][s][l]),pack_half2(p->b[s][l]));
#endif
            if(use_amplitude && s<A)amp[i]=pack_half2(p->gain[s][l]);
        }
        __syncwarp();
    }
#if ADAPTIVE_CURRENT
    P slow[J]={};
#endif
    __shared__ Votes votes;
    __shared__ int port[32];
    auto inbound=[&](unsigned bits){
        int count=__popc(bits);
        if(width>1){
            if(!l)port[u]=count;
            __syncthreads();
            count=port[link?(u?u-1:width-1):u];
            __syncthreads();
        }
        return count*j.portal;
    };
#define PORTAL_CURRENT(bits) inbound(bits)
#define BANK_PASS 1
#include "warp_body7.cuh"
#undef BANK_PASS
#undef PORTAL_CURRENT
} // namespace resident

extern "C" int plan7(int width,int cached,int *out){
    if(width<1 || width>32)return cudaErrorInvalidConfiguration;
    auto fn=cached?(Entry)bank<true>:(Entry)bank<false>;
    int bytes=cached?width*bytes7:0,dev,limit,blocks;
    cudaFuncAttributes f{};
    CHECK(cudaGetDevice(&dev));
    CHECK(cudaDeviceGetAttribute(&limit,cudaDevAttrMaxSharedMemoryPerBlockOptin,dev));
    CHECK(cudaFuncGetAttributes(&f,fn));
    if(width*32>f.maxThreadsPerBlock || bytes+f.sharedSizeBytes>limit)return cudaErrorInvalidConfiguration;
    if(bytes>f.maxDynamicSharedSizeBytes){
        CHECK(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));
    }
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,fn,width*32,bytes));
    if(!blocks)return cudaErrorInvalidConfiguration;
    int v[]={blocks,f.numRegs,int(f.localSizeBytes),int(f.sharedSizeBytes)+bytes};
    std::copy_n(v,4,out);
    return 0;
}
extern "C" int fire7(Job *jobs,Packed *p,int n,int batch,int width,int link,int cached,cudaStream_t st){
    if(width<1 || width>32 || n%width || batch<1 || batch>65535)return cudaErrorInvalidConfiguration;
    dim3 grid(n/width,batch);
    if(cached)bank<true><<<grid,width*32,width*bytes7,st>>>(jobs,p,width,link);
    else bank<false><<<grid,width*32,0,st>>>(jobs,p,width,link);
    return cudaGetLastError();
}
extern "C" int job_bytes7(){return sizeof(Job);}
