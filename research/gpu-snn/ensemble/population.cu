// SPDX-License-Identifier: Apache-2.0
#define HYBRID_REGION_SHARED_TENSOR_BIAS 1
#define HYBRID_REGION_SHARED_TENSOR_WORDS 0
#define HYBRID_REGION_SHARED_EDGE_WORDS 0
#define HYBRID_REGION_RELAY_FORWARD_OUTPUT 1
#include "region_snn.cu"
#include "native.cuh"
extern "C" const void* sync_fn();

namespace population {
using namespace region_snn;
using namespace ensemble;

// All warps, including any padding, visit this same point in clock order.
__device__ __noinline__ void exchange(bool all) {
    if(all) cooperative_groups::this_grid().sync();
    else __syncthreads();
}

template<int Regions, bool Paged>
__device__ __forceinline__ void update(const Job& j, int r, unsigned warp,
                                        const Word* plan, unsigned* shared) {
    using namespace fast_warp;
    constexpr bool Relay=false;
    const unsigned lane=threadIdx.x&31;
    const unsigned block_threads=blockDim.x;
    auto weights=j.weights;
    auto out_v=j.voltage;
    auto out_spikes=j.spikes;
    const unsigned ticks=j.t;
#include "body.inl"

template<bool Page>
__global__ void execute(Job j) {
    extern __shared__ __align__(16) unsigned space[];
    const unsigned w=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(j.location && !threadIdx.x) j.location[blockIdx.y*gridDim.x+blockIdx.x]=sm();
    for(int r=blockIdx.y;r<j.n;r+=gridDim.y){
        if(j.ready && !threadIdx.x) atomicMin(j.timing+3*r,now());
        if(w<unsigned(j.w)){
            auto p=j.plan+size_t(w)*plan_stride;
            if(p[0]==1) update<1,Page>(j,r,w,p,space);
            else if(p[0]==2) update<2,Page>(j,r,w,p,space);
            else update<3,Page>(j,r,w,p,space);
        } else if constexpr(!Page) {
            for(int t=1;t<=j.t;++t){
                if(j.width!=1) exchange(j.width==0);
                if(j.loop && (t%j.interval==0 || t==j.t)){ exchange(true); exchange(true); }
            }
        }
        if constexpr(!Page) {
            if(r+gridDim.y<j.n && j.width!=1) exchange(j.width==0);
            if(j.ready) {
                __syncthreads();
                if(threadIdx.x==0){
                    atomicMax(j.timing+3*r+1,now());
                    Ready(j.ready[r]).fetch_add(1,cuda::memory_order_acq_rel);
                }
            }
        }
    }
}

size_t memory(int mode,int b) {
    if(mode==3) return region_relay_shared_bytes();
    return sizeof(unsigned)*b*(tiles*shared_tile_words*32+(mode==0?6:0));
}
const void* function(int mode){
    if(mode==3) return region_relay_kernel(false);
    if(mode==2) return sync_fn();
    if(mode==1) return reinterpret_cast<const void*>(execute<true>);
    return reinterpret_cast<const void*>(execute<false>);
}
int launch(Job& j, int mode, int gy, cudaStream_t stream) {
    int b=j.b;
    const void* fn=function(mode);
    size_t bytes=memory(mode,b);
    dim3 grid((j.w+b-1)/b,gy), block(b*32);
    if(mode>=2){
        if(mode==3) grid.x=blocks;
        int poll=1;
        unsigned *none=nullptr;
        void* args[]={&j.weights,&j.plan,&j.boxes,&j.voltage,&j.spikes,&j.t,&poll,&none,&none};
        return cudaLaunchCooperativeKernel(fn,grid,block,args,bytes,stream);
    }
    void* args[]={&j};
    if(mode==0 && (j.width==0 || j.loop)){
        if(gy!=1) return cudaErrorInvalidConfiguration;
        return cudaLaunchCooperativeKernel(fn,grid,block,args,bytes,stream);
    }
    return cudaLaunchKernel(fn,grid,block,args,bytes,stream);
}
} // namespace population

extern "C" int population_info(int mode,int b,int* dest){
    namespace p=population;
    cudaFuncAttributes f{};
    auto fn=p::function(mode);
    auto bytes=p::memory(mode,b);
    auto ret=cudaFuncGetAttributes(&f,fn);
    if(ret) return ret;
    int count=0;
    if(b*32<=f.maxThreadsPerBlock && bytes<=f.maxDynamicSharedSizeBytes){
        ret=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&count,fn,b*32,bytes);
        if(ret) return ret;
    }
    int props[]={count,f.numRegs,int(f.localSizeBytes),int(bytes+f.sharedSizeBytes),
                 f.maxThreadsPerBlock,region_snn::warps,region_snn::cells,
                 region_snn::weight_stride,int(plan_words),region_graph::roi_count,
                 region_snn::block_warps+1, region_snn::groups*32,
                 4*region_snn::tiles+2*region_snn::pairs+2};
    std::copy_n(props,sizeof(props)/sizeof(int),dest);
    return 0;
}
extern "C" int population_call(ensemble::Job* j,int mode,int gy,cudaStream_t stream) {
    return population::launch(*j,mode,gy,stream);
}

extern "C" int original_data(unsigned seed,float* out,unsigned* routes,unsigned* relay){
    using namespace region_snn;
    const auto v=generate_weights(warps,seed);
    std::copy(v.begin(),v.end(),out);
    int err=region_build_plan(relay,plan_words);
    if(err) return err;
    const auto graph=region_graph::build_matched();
    std::fill_n(routes,warps*plan_stride,0u);
    for(int i=0;i<warps;++i){
        auto p=routes+i*plan_stride;
        int first=graph.warp_roi_start[i],end=graph.warp_roi_start[i+1];
        p[0]=end-first; p[1]=first;
        std::array<unsigned,region_graph::roi_count> m{};
        for(int dst=first;dst<end;++dst)
            for(int src:graph.neighbors[dst]) m[src]|=1u<<(dst-first);
        int k=0;
        for(int src=0;src<region_graph::roi_count;++src) if(m[src]){
            if(k>=64) return 8;
            p[4+k++]=(src<<3)|m[src];
        }
        p[3]=(k+31)/32;
    }
    return 0;
}
