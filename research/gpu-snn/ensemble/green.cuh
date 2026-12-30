// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>

// A one-CTA head can occupy at most one SM. Ask the driver what allocation
// can actually support that CTA. Keep every remaining SM for the producer.
// Avoid cluster operations, so relaxing co-scheduling is a valid alternative.
struct Partitions {
    int default_min=0, relaxed_min=0, chosen=-1, psms=0, hsms=0, error=0;
    cudaStream_t producer=nullptr,head=nullptr;
#if CUDA_VERSION >= 12080
    CUgreenCtx pc=nullptr,hc=nullptr;
    CUdevResource part[2]{},rest[2]{};
    bool check(CUresult code){
        if(code==CUDA_SUCCESS) return true;
        error=int(code); return false;
    }
    void split(CUdevice d,int total){
        CUdevResource all{};
        if(!check(cuDeviceGetDevResource(d,&all,CU_DEV_RESOURCE_TYPE_SM))) return;
        for(int mode=0;mode<2;mode++){
            unsigned flags=mode?unsigned(CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING):0;
            for(int requested=1;requested<total;requested++){
                unsigned n=1;
                CUresult r=cuDevSmResourceSplitByCount(&part[mode],&n,&all,&rest[mode],flags,requested);
                if(r==CUDA_ERROR_NOT_SUPPORTED) break;
                if(r!=CUDA_SUCCESS || !n) continue;
                if(part[mode].sm.smCount && rest[mode].sm.smCount){
                    (mode?relaxed_min:default_min)=int(part[mode].sm.smCount);
                }
                break;
            }
        }
    }
    bool create(CUdevice d, CUdevResource& group,CUgreenCtx& context,
                cudaStream_t& stream,int& assigned){
        CUdevResourceDesc spec{};
        if(!check(cuDevResourceGenerateDesc(&spec,&group,1))) return false;
        if(!check(cuGreenCtxCreate(&context,spec,d,CU_GREEN_CTX_DEFAULT_STREAM))) return false;
        CUdevResource actual{};
        if(!check(cuGreenCtxGetDevResource(context,&actual,CU_DEV_RESOURCE_TYPE_SM)))return false;
        assigned=int(actual.sm.smCount);
        CUstream st=nullptr;
        if(!check(cuGreenCtxStreamCreate(&st,context,CU_STREAM_NON_BLOCKING,0))) return false;
        stream=reinterpret_cast<cudaStream_t>(st);
        return assigned>0;
    }
    bool init(int device,int total){
        CUdevice d;
        if(!check(cuDeviceGet(&d,device)))return false;
        split(d,total);
        int first=relaxed_min && (!default_min||relaxed_min<default_min)?1:0;
        for(int j=0;j<2;j++){
            int m=j?1-first:first;
            if(!(m?relaxed_min:default_min)) continue;
            if(create(d,part[m],hc,head,hsms) && create(d,rest[m],pc,producer,psms)
                && hsms+psms<=total){
                chosen=m;
                return true;
            }
            release();
        }
        return false;
    }
    void release(){
        if(head) cuStreamDestroy(reinterpret_cast<CUstream>(head));
        if(producer) cuStreamDestroy(reinterpret_cast<CUstream>(producer));
        if(pc) cuGreenCtxDestroy(pc);
        if(hc) cuGreenCtxDestroy(hc);
        producer=head=nullptr; pc=hc=nullptr;
    }
    ~Partitions(){release();}
#else
    bool init(int,int){error=-1;return false;}
#endif
};
