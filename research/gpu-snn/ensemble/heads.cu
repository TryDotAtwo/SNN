// SPDX-License-Identifier: Apache-2.0
#include "native.cuh"
#include "green.cuh"
namespace population {
int launch(ensemble::Job&, int, int, cudaStream_t);
}
namespace ensemble {

__global__ void batch(Job j,int slot,int apply_decoder){
    int r=blockIdx.x;
    Neurons h;
    if(slot>=0){
        // Persistent state for the exact paged path (including closed loops).
        Neurons* bank=reinterpret_cast<Neurons*>(j.audit);
        int index=32*r+threadIdx.x;
        if(slot) h=bank[index];
        upper(j,r,slot,h);
        bank[index]=h;
        if(apply_decoder) decode(j,r,slot,h);
        return;
    }
    for(int s=0;s<j.slots;++s){
        upper(j,r,s,h);
        if(apply_decoder) decode(j,r,s,h);
    }
}

__global__ void consumer(Job j,Time budget,int resume,bool wait_for_producer) {
    unsigned lane=threadIdx.x;
    unsigned count=(j.w+j.b-1)/j.b;
    Time origin=now();
    if(!lane) j.audit[resume?3:2]=sm();
    for(int r=resume;r<j.n;++r) {
        if(wait_for_producer){
            int status=0;
            if(lane==0){
                while(Ready(j.ready[r]).load(cuda::memory_order_acquire)<count){
                    if(now()-origin>=budget){status=1; break;}
                }
            }
            if(__shfl_sync(full,status,0)){
                if(lane==0){ j.audit[1]=1; j.audit[4]=r; }
                return;
            }
            __syncwarp();
        }
        Neurons h;
        for(int s=0;s<j.slots;++s){
            upper(j,r,s,h);
            decode(j,r,s,h);
        }
        __syncwarp();
        if(!lane){
            j.timing[3*r+2]=now();
            j.audit[0]=r+1;
        }
    }
}
}

extern "C" int head_call(ensemble::Job* job,int slot,int decode,cudaStream_t stream) {
    ensemble::batch<<<job->n,32,0,stream>>>(*job,slot,decode);
    return cudaGetLastError();
}

struct Service {
    Partitions green;
    cudaStream_t p=nullptr,h=nullptr;
    cudaEvent_t published=nullptr;
    bool owned=false;
    ~Service(){
        if(published) cudaEventDestroy(published);
        if(owned && p) cudaStreamDestroy(p);
        if(owned && h) cudaStreamDestroy(h);
    }
};
#define TRY(X) do{int rc=(X); if(rc) return rc;}while(0)
extern "C" int create_service(Service** dest,int isolated,int* props){
    int d,total;
    TRY(cudaGetDevice(&d));
    TRY(cudaDeviceGetAttribute(&total,cudaDevAttrMultiProcessorCount,d));
    auto s=new Service;
    *dest=s;
    if(isolated){
        auto& g=s->green;
        bool success=g.init(d,total);
        int fields[]={g.default_min,g.relaxed_min,g.chosen,g.psms,g.hsms,g.error};
        for(int i=0;i<6;++i) props[i]=fields[i];
        if(!success) return -1;
        s->p=g.producer; s->h=g.head;
    }else{
        s->owned=true;
        TRY(cudaStreamCreateWithFlags(&s->p,cudaStreamNonBlocking));
        TRY(cudaStreamCreateWithFlags(&s->h,cudaStreamNonBlocking));
    }
    TRY(cudaEventCreateWithFlags(&s->published,cudaEventDisableTiming));
    return 0;
}
extern "C" void release_service(Service* s){delete s;}
extern "C" int serve(Service* s,ensemble::Job* job,int concurrent,ensemble::Time budget){
    using namespace ensemble;
    auto& j=*job;
    if(j.width<=0 || j.loop || !j.ready || !j.decoder) return cudaErrorInvalidValue;
    // Finite storage for the declared burst. A timed-out consumer cannot
    // block the producer. Resume the exact suffix after publication.
    TRY(cudaMemsetAsync(j.ready,0,j.n*sizeof(unsigned),s->p));
    TRY(cudaMemsetAsync(j.audit,0,5*sizeof(unsigned),s->p));
    TRY(cudaMemsetAsync(j.timing,0,3*j.n*sizeof(Time),s->p));
    TRY(cudaMemset2DAsync(j.timing,3*sizeof(Time),255,sizeof(Time),j.n,s->p));
    TRY(cudaEventRecord(s->published,s->p));
    TRY(cudaStreamWaitEvent(s->h,s->published,0));
    if(concurrent) {
        consumer<<<1,32,0,s->h>>>(j,budget,0,true);
        TRY(cudaGetLastError());
    }
    TRY(population::launch(j,0,1,s->p));
    TRY(cudaEventRecord(s->published,s->p));
    TRY(cudaStreamWaitEvent(s->h,s->published,0));
    if(!concurrent){
        consumer<<<1,32,0,s->h>>>(j,budget,0,false);
        TRY(cudaGetLastError());
    }
    TRY(cudaStreamSynchronize(s->p));
    TRY(cudaStreamSynchronize(s->h));
    unsigned complete=0;
    TRY(cudaMemcpy(&complete,j.audit,sizeof(unsigned),cudaMemcpyDeviceToHost));
    if(complete<unsigned(j.n)){
        consumer<<<1,32,0,s->h>>>(j,budget,complete,false);
        TRY(cudaGetLastError());
        TRY(cudaStreamSynchronize(s->h));
    }
    return 0;
}
