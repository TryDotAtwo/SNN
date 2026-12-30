// One reset-to-answer stream on one CTA. No query format in the executor.
// The reduction uses the original probe width, normalization and cuBLAS head.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Byte = unsigned char;
struct Header { int n, r, syn, aux, ticks, regions, bands, bin; };
struct Cell { int pool, scalar, bias, theta, base, degree; };
struct Pool { int id, denom, band, gain, base, degree; };
struct Arc { int source, w; };
struct View {
    Cell *cells;
    Pool *pools;
    Arc *local, *remote;
    float *gains, *head;
    unsigned *counts;
    float *features, *logits;
    Byte *row;
    int *result;
    half *table;
};
thread_local std::string error;
void ck(cudaError_t e) {
    if (e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void blas(cublasStatus_t e) {
    if (e!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS status "+std::to_string(int(e)));
}

__global__ void encode(View v, int bands) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < bands*256)
        v.table[i] = __float2half_rn(v.gains[i/256] * log1pf(float(i%256)));
}
__device__ inline half f(int repr) { return __ushort_as_half((unsigned short)repr); }

__global__ void execute(Header h, View v) {
    extern __shared__ unsigned cache[];
    unsigned* sums = cache;
    half* drive = reinterpret_cast<half*>(sums+h.r);
    Byte* prev = reinterpret_cast<Byte*>(drive+h.r);
    Byte* next = prev+h.n;
    int lane = threadIdx.x, step = blockDim.x;
    for (int i=lane;i<h.r;i+=step) sums[i]=0;
    for (int i=lane;i<h.n;i+=step) prev[i]=0;
    for (int t=0;t<h.ticks;++t) {
        __syncthreads();
        for (int r=lane;r<h.r;r+=step) {
            Pool p = v.pools[r];
            unsigned k = 0;
            for(int j=p.base;j<p.base+p.degree;++j) {
                Arc e=v.remote[j]; k+=e.w*prev[e.source];
            }
            half ext = p.band<0 ? __float2half(0.f)
                       : v.table[256*p.band+v.row[t*h.bands+p.band]];
            drive[r] = __hfma(f(p.gain), __float2half_rn(float(k)/2048.f), ext);
        }
        __syncthreads();
        for (int i=lane;i<h.n;i+=step) {
            Cell c=v.cells[i];
            half raw = f(c.bias);
            if(c.scalar) raw=__hadd(raw,drive[c.pool]);
            for (int j=c.base;j<c.base+c.degree;++j) {
                Arc e=v.local[j];
                if (prev[e.source]) raw=__hadd(raw,f(e.w));
            }
            if(!c.scalar) raw=__hadd(raw,drive[c.pool]);
            bool spike=__hge(raw,f(c.theta));
            next[i]=Byte(spike);
            if(spike) atomicAdd(sums+c.pool,1U);
        }
        if ((t+1)%h.bin==0) {
            __syncthreads();
            for(int r=lane;r<h.r;r+=step) {
                Pool p = v.pools[r];
                int col = (t/h.bin)*h.regions+p.id;
                unsigned count=sums[r];
                v.counts[col]=count;
                v.features[col]=8.f*float(count)/float(p.denom*h.bin);
                sums[r]=0;
            }
        }
        Byte* old=prev; prev=next; next=old;
    }
}

__global__ void finish(View v, int width) {
    v.logits[0]+=v.head[2*width];
    v.logits[1]+=v.head[2*width+1];
    *v.result=int(v.logits[1]>v.logits[0]);
}

struct Run {
    Header h{};
    View v{};
    std::vector<void*> allocations;
    cublasHandle_t handle{};
    int width{}, threads{}, bytes{};
    ~Run() {
        if(handle) cublasDestroy(handle);
        for(void* p:allocations) cudaFree(p);
    }
    template<class T> T* reserve(size_t n) {
        if(!n) return nullptr;
        T* p=nullptr;
        ck(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));
        allocations.push_back(p);
        return p;
    }
    template<class T> T* take(std::ifstream& stream, size_t n) {
        if(!n) return nullptr;
        std::vector<T> src(n);
        stream.read(reinterpret_cast<char*>(src.data()),n*sizeof(T));
        T* ptr=reserve<T>(n);
        ck(cudaMemcpy(ptr,src.data(),n*sizeof(T),cudaMemcpyHostToDevice));
        return ptr;
    }
    void open(const char* path) {
        // Read a trusted local build product of reduce.py, not an interchange file.
        std::ifstream stream(path,std::ios::binary);
        stream.exceptions(std::ios::badbit|std::ios::failbit);
        stream.read(reinterpret_cast<char*>(&h),sizeof(h));
        if(h.n<=0 || h.r<=0 || h.syn<0 || h.aux<0 || h.bin<=0 || h.ticks<=0 ||
           h.bands<=0 || h.regions<h.r || h.ticks%h.bin) throw std::runtime_error("layout");
        width=h.regions*(h.ticks/h.bin);
        bytes=h.r*(sizeof(unsigned)+sizeof(half)) + 2*h.n;
        int device,limit,optin;
        ck(cudaGetDevice(&device));
        ck(cudaDeviceGetAttribute(&limit,cudaDevAttrMaxSharedMemoryPerBlock,device));
        ck(cudaDeviceGetAttribute(&optin,cudaDevAttrMaxSharedMemoryPerBlockOptin,device));
        if(bytes>limit) {
            if(bytes>optin) throw std::runtime_error("use native: CTA working set exceeds device");
            ck(cudaFuncSetAttribute(execute,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));
        }
        int grid;
        ck(cudaOccupancyMaxPotentialBlockSize(&grid,&threads,execute,bytes,h.n));
        if(threads<=0) throw std::runtime_error("use native: no resident CTA");
        v.cells=take<Cell>(stream,h.n);
        v.pools=take<Pool>(stream,h.r);
        v.local=take<Arc>(stream,h.syn);
        v.remote=take<Arc>(stream,h.aux);
        v.gains=take<float>(stream,h.bands);
        v.head=take<float>(stream,2*width+2);
        v.features=reserve<float>(width);
        v.counts=reserve<unsigned>(width);
        ck(cudaMemset(v.features,0,width*sizeof(float)));
        ck(cudaMemset(v.counts,0,width*sizeof(unsigned)));
        v.logits=reserve<float>(2);
        v.row=reserve<Byte>(h.ticks*h.bands);
        v.result=reserve<int>(1);
        v.table=reserve<half>(h.bands*256);
        encode<<<h.bands,256>>>(v,h.bands);
        ck(cudaGetLastError());
        blas(cublasCreate(&handle));
        ck(cudaDeviceSynchronize());
    }
    int infer(const Byte* packet) {
        ck(cudaMemcpy(v.row,packet,h.ticks*h.bands,cudaMemcpyHostToDevice));
        execute<<<1,threads,bytes>>>(h,v);
        ck(cudaGetLastError());
        float one=1.f,zero=0.f;
        blas(cublasSgemv(handle,CUBLAS_OP_T,width,2,&one,v.head,width,v.features,1,&zero,v.logits,1));
        finish<<<1,1>>>(v,width);
        int result;
        ck(cudaMemcpy(&result,v.result,sizeof(int),cudaMemcpyDeviceToHost));
        return result;
    }
};
}
extern "C" const char* small_error() { return error.c_str(); }
extern "C" void* small_create(const char* path) {
    try {
        auto r=std::make_unique<Run>();
        r->open(path);
        return r.release();
    } catch(const std::exception& e){ error=e.what(); return nullptr; }
}
extern "C" void small_free(void* handle) { delete static_cast<Run*>(handle); }
extern "C" int small_infer(void* handle,const Byte* packet) {
    try { return static_cast<Run*>(handle)->infer(packet); }
    catch(const std::exception& e) { error=e.what(); return -1; }
}
extern "C" int small_read(void* handle,float* logits,unsigned* counts) {
    try {
        auto r=static_cast<Run*>(handle);
        ck(cudaMemcpy(logits,r->v.logits,2*sizeof(float),cudaMemcpyDeviceToHost));
        if(counts) ck(cudaMemcpy(counts,r->v.counts,r->width*sizeof(unsigned),cudaMemcpyDeviceToHost));
        return 0;
    } catch(const std::exception& e) { error=e.what(); return -1; }
}
