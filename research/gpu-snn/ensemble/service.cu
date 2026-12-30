// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>
#include <cuda_runtime.h>
#include "tile.cuh"
#include "green.cuh"
#include <chrono>
#include <cstring>
#include <vector>
#include <stdexcept>
#include <cstdio>
#include <string>
#include <algorithm>

using U64=unsigned long long;
using I64=long long;
using Ready=cuda::atomic_ref<unsigned,cuda::thread_scope_device>;
using Answer=cuda::atomic_ref<int,cuda::thread_scope_system>;
struct Stamp {U64 begin,end,wait; int sm;};
__device__ __forceinline__ U64 gclock(){
    U64 t; asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));return t;
}
__device__ __forceinline__ int current_sm(){
    unsigned sm;asm volatile("mov.u32 %0, %%smid;":"=r"(sm));return int(sm);
}
struct Queue {
    int records,ticks,warps,width,groups,classes,chunk,capacity,scale,lookup;
    U64 patience;
    float *x,*drive,*threshold,*leak,*gains;
    unsigned *weights,*mask,*ready;
    int *read,*bias,*result;
    Stamp *ps,*hs;
};

template<bool Publish>
__global__ void produce(Queue q,int r){
    extern __shared__ unsigned ring[];
    const int slot=r%q.capacity, base=blockIdx.x*blockDim.x/32;
    int tile=base+threadIdx.x/32, lane=threadIdx.x&31;
    Stamp* st=q.ps+r*q.groups+blockIdx.x;
    if(!threadIdx.x){st->sm=current_sm();st->begin=gclock();st->wait=0;}
    Tile state;
    state.init(32*tile+lane,q.weights,q.drive,q.threshold,q.leak,q.gains);
    int boundary=q.chunk;
    for(int t=0;t<q.ticks;t++){
        unsigned m=state.step(q.x[slot*q.ticks+t],q.width,ring);
        Tile::publish(m,q.mask+((size_t(slot)*q.ticks+t)*q.warps+tile)*8);
        if(Publish && (t+1==boundary || t+1==q.ticks)){
            __syncthreads();
            if(!threadIdx.x) Ready(q.ready[slot*q.groups+blockIdx.x]).store(
                    unsigned(r*q.ticks+t+1),cuda::memory_order_release);
            boundary+=q.chunk;
        }
    }
    __syncthreads();
    if(!threadIdx.x) st->end=gclock();
}

// Integer accumulation allows reassociation without changing the spike train.
// The caller proves that the L1 contribution of all inputs plus bias fits.
__device__ __forceinline__ int dot(const Queue& q,const unsigned* mask,int cls){
    int value=0,lane=threadIdx.x&31;
    for(int j=lane;j<q.warps*8;j+=32){
        unsigned bits=mask[j]; int col=cls*q.warps*8+j;
        if(q.lookup){
            auto table=q.read+col*128;
            #pragma unroll
            for(int a=0;a<8;a++){
                value+=table[16*a+(bits&15)];bits>>=4;
            }
        }else{
            while(bits){
                int bit=__ffs(bits)-1;
                value+=q.read[col*32+bit];bits&=bits-1;
            }
        }
    }
    #pragma unroll
    for(int j=16;j;j>>=1) value+=__shfl_down_sync(0xffffffff,value,j);
    return value;
}

// No consuming CTA can wait forever. A progress timeout relinquishes the GPU
// and the host replays the unfinished suffix from its still-owned slots.
template<bool Resident>
__global__ void consume(Queue q,int first,int end){
    extern __shared__ int votes[];
    __shared__ int expired;
    int cls=threadIdx.x/32,lane=threadIdx.x&31;
    for(int r=first;r<end;r++){
        int slot=r%q.capacity;
        auto st=q.hs+r;
        if(!threadIdx.x){
            expired=0;st->sm=current_sm();st->wait=0;st->begin=gclock();
        }
        __syncthreads();
        I64 potential=0;int count=0;
        for(int begin=0;begin<q.ticks;begin+=q.chunk){
            int stop=min(begin+q.chunk,q.ticks);
            if(Resident){
                if(!threadIdx.x){
                    U64 start=gclock();
                    for(int j=0;j<q.groups && !expired;j++){
                        Ready ready(q.ready[slot*q.groups+j]);
                        while(ready.load(cuda::memory_order_acquire)<unsigned(r*q.ticks+stop)){
                            if(gclock()-start>q.patience){expired=1;break;}
                        }
                    }
                    st->wait+=gclock()-start;
                }
                __syncthreads();
                if(expired){
                    if(!threadIdx.x) Answer(q.result[q.records]).store(r,cuda::memory_order_release);
                    return;
                }
            }
            for(int t=begin;t<stop;t++){
                auto row=q.mask+(size_t(slot)*q.ticks+t)*q.warps*8;
                int current=dot(q,row,cls);
                if(!lane){
                    potential+=I64(current)+q.bias[cls];
                    if(potential>=q.scale){count++;potential-=q.scale;}
                }
            }
        }
        if(!lane)votes[cls]=count;
        __syncthreads();
        if(!threadIdx.x){
            int win=0;
            for(int j=1;j<q.classes;j++) if(votes[j]>votes[win]) win=j;
            st->end=gclock();
            Answer(q.result[r]).store(win,cuda::memory_order_release);
        }
        __syncthreads();
    }
}

inline void check(cudaError_t e,const char* action){
    if(e!=cudaSuccess) throw std::runtime_error(std::string(action)+" "+cudaGetErrorString(e));
}
#define GPU(x) check((x),#x)
static I64 now_ns(){
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
struct Buffers {
    std::vector<void*> allocated,pinned;
    size_t gpu_bytes=0,pin_bytes=0;
    template<class T> T* device(size_t n,const void* source=nullptr){
        T* p=nullptr;GPU(cudaMalloc(&p,n*sizeof(T)));
        allocated.push_back(p);gpu_bytes+=n*sizeof(T);
        if(source) GPU(cudaMemcpy(p,source,n*sizeof(T),cudaMemcpyHostToDevice));
        return p;
    }
    template<class T> T* mapped(size_t n){
        T* p=nullptr;GPU(cudaHostAlloc(&p,n*sizeof(T),cudaHostAllocMapped));
        pinned.push_back(p);pin_bytes+=n*sizeof(T);
        return p;
    }
    ~Buffers(){for(auto x:allocated)cudaFree(x);for(auto x:pinned)cudaFreeHost(x);}
};
struct Streams {
    Partitions split;
    cudaStream_t p=nullptr,h=nullptr;
    bool green=false;
    std::vector<cudaEvent_t> events;
    void setup(int device,int sms,int method,int depth){
        if(method==3||method==4)green=split.init(device,sms);
        if(green){p=split.producer;h=split.head;}
        else{
            GPU(cudaStreamCreateWithFlags(&p,cudaStreamNonBlocking));
            GPU(cudaStreamCreateWithFlags(&h,cudaStreamNonBlocking));
        }
        for(int j=0;j<depth;j++){
            cudaEvent_t event;GPU(cudaEventCreateWithFlags(&event,cudaEventDisableTiming));
            events.push_back(event);
        }
    }
    ~Streams(){
        for(auto e:events) cudaEventDestroy(e);
        if(!green){if(p)cudaStreamDestroy(p);if(h)cudaStreamDestroy(h);}
    }
};

extern "C" int stream_info(int words_per_record,int* out,int cap){
  try{
    int dev;GPU(cudaGetDevice(&dev));cudaDeviceProp p;GPU(cudaGetDeviceProperties(&p,dev));
    cudaFuncAttributes info;GPU(cudaFuncGetAttributes(&info,produce<true>));
    int count=std::min(cap-7,info.maxThreadsPerBlock/32);
    out[0]=p.multiProcessorCount;out[1]=count;out[2]=info.numRegs;
    out[3]=info.localSizeBytes;out[4]=p.canMapHostMemory;
    out[5]=p.warpSize;out[6]=p.maxThreadsPerMultiProcessor;
    for(int w=1;w<=count;w++){
        int nb=0;
        GPU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb,produce<true>,32*w,128*w));
        out[6+w]=nb;
    }
    return 0;
  }catch(...){return -1;}
}
// method 0 serial, 1 event pipeline, 2 resident on ordinary streams,
// 3 resident in green contexts, 4 serialized using the same SM allocation.
extern "C" int run_stream(const I64* cfg,const void** data,I64* summary,I64* rows,
                          I64* stages,char* message,int message_size){
  try {
    I64 cold=now_ns();
    int n=cfg[0],t=cfg[1],w=cfg[2],width=cfg[3],c=cfg[4],method=cfg[5];
    int block=cfg[6],chunk=cfg[7],cap=cfg[8],scale=cfg[9],lut=cfg[10];
    I64 period=cfg[11],patience=cfg[12];
    if(n<=0||t<=0||w<=0||width<=0||block<=0||w%block||block%width||
       c<=0||c>32||chunk<=0||cap<=0||scale<=0||I64(n)*t>2147483647LL)
        throw std::runtime_error("illegal stream shape");
    int device;GPU(cudaGetDevice(&device));
    cudaDeviceProp prop; GPU(cudaGetDeviceProperties(&prop,device));
    if(!prop.canMapHostMemory)throw std::runtime_error("requires mapped host store");
    Streams stream;stream.setup(device,prop.multiProcessorCount,method,cap);
    Buffers b;
    int groups=w/block;
    Queue q{n,t,w,width,groups,c,chunk,cap,scale,lut,U64(patience)};
    q.x=b.device<float>(size_t(t)*cap);
    q.weights=b.device<unsigned>(w*128,data[1]);
    q.drive=b.device<float>(w*128,data[2]);
    q.threshold=b.device<float>(w*128,data[3]);
    q.leak=b.device<float>(w*128,data[4]);
    q.gains=b.device<float>(3,data[5]);
    q.mask=b.device<unsigned>(size_t(t)*cap*w*8);
    q.ready=b.device<unsigned>(groups*cap);
    GPU(cudaMemset(q.ready,0,sizeof(unsigned)*groups*cap));
    q.read=b.device<int>(size_t(c)*w*256*(lut?4:1),data[6]);
    q.bias=b.device<int>(c,data[7]);
    q.ps=b.device<Stamp>(size_t(n)*groups);q.hs=b.device<Stamp>(n);
    float* input=b.mapped<float>(size_t(t)*cap);
    int* result=b.mapped<int>(n+1);
    GPU(cudaHostGetDevicePointer(&q.result,result,0));
    std::fill(result,result+n+1,-1);
    GPU(cudaDeviceSynchronize());
    int pb=0,hb=0;
    GPU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&pb,produce<true>,32*block,128*block));
    GPU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&hb,consume<true>,32*c,sizeof(int)*c));
    if(!pb||!hb)throw std::runtime_error("zero residency");
    bool resident=method==2||method==3;
    int recovered=-1;
    auto h=stream.h,p=stream.p;
    int submitted=0,finished=0;
    const float* host_x=static_cast<const float*>(data[0]);
    I64 start=now_ns();
    if(resident){
        consume<true><<<1,c*32,c*sizeof(int),h>>>(q,0,n);
        GPU(cudaPeekAtLastError());
    }
    while(finished<n){
        while(finished<submitted){
            int a=Answer(result[finished]).load(cuda::memory_order_acquire);
            if(a<0)break;
            rows[finished*4+2]=now_ns()-start;
            rows[finished*4+3]=a;
            finished++;
        }
        if(resident){
            int miss=Answer(result[n]).load(cuda::memory_order_acquire);
            if(miss>=0){
                GPU(cudaStreamSynchronize(h));
                recovered=miss;resident=false;
                for(int i=miss;i<submitted;i++)
                    consume<false><<<1,c*32,c*sizeof(int),p>>>(q,i,i+1);
                GPU(cudaPeekAtLastError());
            }
        }
        if(submitted<n && submitted-finished<cap && now_ns()-start>=period*submitted){
            int r=submitted,slot=r%cap;
            rows[r*4]=period*r;
            rows[r*4+1]=now_ns()-start;
            std::memcpy(input+slot*t,host_x+size_t(r)*t,sizeof(float)*t);
            GPU(cudaMemcpyAsync(q.x+slot*t,input+slot*t,sizeof(float)*t,cudaMemcpyHostToDevice,p));
            if(resident) produce<true><<<groups,block*32,block*128,p>>>(q,r);
            else produce<false><<<groups,block*32,block*128,p>>>(q,r);
            GPU(cudaPeekAtLastError());
            if(!resident){
                if(method==1||method==4){
                    GPU(cudaEventRecord(stream.events[slot],p));
                    GPU(cudaStreamWaitEvent(h,stream.events[slot],0));
                    consume<false><<<1,c*32,c*sizeof(int),h>>>(q,r,r+1);
                }else{
                    consume<false><<<1,c*32,c*sizeof(int),p>>>(q,r,r+1);
                }
                GPU(cudaPeekAtLastError());
            }
            submitted++;
        }else if(finished<submitted){
            // Surface launch failures even when no later operation would synchronize.
            auto status=cudaStreamQuery(p);
            if(status!=cudaSuccess && status!=cudaErrorNotReady)GPU(status);
            status=cudaStreamQuery(h);
            if(status!=cudaSuccess && status!=cudaErrorNotReady)GPU(status);
        }
    }
    I64 last=now_ns();
    GPU(cudaStreamSynchronize(p));GPU(cudaStreamSynchronize(h));
    I64 drained=now_ns();
    std::vector<Stamp> ps(n*groups),hs(n);
    GPU(cudaMemcpy(ps.data(),q.ps,ps.size()*sizeof(Stamp),cudaMemcpyDeviceToHost));
    GPU(cudaMemcpy(hs.data(),q.hs,hs.size()*sizeof(Stamp),cudaMemcpyDeviceToHost));
    // Return relative clocks only. Per-block times expose partition use and interference.
    U64 origin=std::min(ps.front().begin,hs.front().begin);
    for(auto& s:ps)origin=std::min(origin,s.begin);
    for(auto& s:hs)origin=std::min(origin,s.begin);
    for(int i=0;i<n;i++)for(int j=0;j<=groups;j++){
        const auto& s=j==groups?hs[i]:ps[i*groups+j];
        auto out=stages+(size_t(i)*(groups+1)+j)*4;
        out[0]=I64(s.begin-origin);out[1]=I64(s.end-origin);out[2]=s.wait;out[3]=s.sm;
    }
    I64 vals[]={start-cold,last-start,drained-start,I64(b.gpu_bytes),I64(b.pin_bytes),
       int(stream.green),stream.split.default_min,stream.split.relaxed_min,stream.split.chosen,
       stream.split.psms,stream.split.hsms,stream.split.error,recovered,pb,hb,
       I64((ps.size()+hs.size())*sizeof(Stamp)),prop.multiProcessorCount};
    std::copy(std::begin(vals),std::end(vals),summary);
    return 0;
  }catch(const std::exception& e){
    std::snprintf(message,message_size,"%s",e.what());
    return -1;
  }
}
