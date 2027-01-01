// SPDX-License-Identifier: Apache-2.0
// Single-warp inference only. No optimizer, backpropagation, history of
// voltages, or device-side index lookup in a learned cycle.
#include "region_snn_device.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#if INPUT_BANKS
#include "neuron_laws.cuh"
#endif
#ifndef CELL_RESET
#define CELL_RESET 0
#endif
#ifndef CELL_ORDER
#define CELL_ORDER 0,1,2,3,4,5,6,7,8,9,10,11
#endif
#ifndef CONSTANT_LIF
#define CONSTANT_LIF 0
#endif
#ifndef AMPLITUDE
#define AMPLITUDE 0
#endif
#ifndef ADAPTIVE_CURRENT
#define ADAPTIVE_CURRENT 0
#endif
namespace resident {
using namespace fast_warp;
using P=__half2;
using H=__half;
constexpr unsigned ALL=0xffffffffu;
constexpr int C=region_snn::cells,M=region_snn::tiles,J=C/64,A=2*M,G=region_snn::pairs;
constexpr int B=M*256,W=B+A*64,D=W+G*128,R=D+G*64,L=R+G*64,U=L+C;
static_assert(C==1984 && M==12 && G==7 && L==region_snn::weight_stride);
static_assert(!region_snn::clique && region_snn::tensor_fanin==16 && region_snn::inputs==2);
struct Job {
    const float *w,*gain,*x,*reader,*encoder,*initial;
    const double *law;
    unsigned *z;
    float *answers;
    int batch,ticks,channels,classes,world;
    float portal;
    const float *adapt,*mix;
#if TOKEN_TABLE
    P *token_drive,*first_drive;
#endif
};
__device__ __forceinline__ size_t at(Job j,int r,int t){return size_t(r)*j.ticks+t;}
__device__ __forceinline__ int lane(){return threadIdx.x&31;}
__device__ __forceinline__ P weight(const float *v,int d=32){return __floats2half2_rn(v[lane()],v[lane()+d]);}
__device__ __forceinline__ float reduce(float x){
    #pragma unroll
    for(int d=16;d;d>>=1)x+=__shfl_xor_sync(ALL,x,d);
    return x;
}
#if TOKEN_TABLE
// Closed, one-hot feedback. Keep the recurrent arithmetic and the exact
// scalar FMA order of the original per-tick mixer. An arbitrary first input
// still uses the encoder. Subsequent input rows are packed once per model.
using Feedback=int;
constexpr int groups=INPUT_BANKS==1?1:INPUT_BANKS/2;
constexpr int units=groups*32;
template<bool Initial>
__global__ void precompute(Job j){
    int id=blockIdx.x/groups,h=blockIdx.x%groups,l=lane();
    float x=Initial?j.x[size_t(id)*32+l]:
                    tanhf(j.encoder[size_t(id)*32+l]+j.encoder[size_t(j.channels)*32+l]);
    int w=32*INPUT_BANKS;
    float a=cell_law::row(x,j.mix,w,h*64+l);
    float b=INPUT_BANKS==1?a:cell_law::row(x,j.mix,w,h*64+l+32);
    P *out=Initial?j.first_drive:j.token_drive;
    out[size_t(id)*units+h*32+l]=__floats2half2_rn(a,-b);
}
#else
using Feedback=float;
#endif
__device__ __noinline__ Feedback advance(Job j,int r,int t,float *state,unsigned lo,unsigned hi){
    int l=lane(),token=0;
    float best=-INFINITY,u[3]={};
    for(int k=0;k<j.classes;++k){
        const float *w=j.reader+size_t(k)*(C+1);
        float sum=0.f;
        #pragma unroll
        for(int s=0;s<J;++s){
            unsigned bits=(s<16?lo:hi)>>(s&15);
            float2 a={float(bits&1u),float((bits>>16)&1u)};
            sum=fmaf(a.x,w[64*s+l],sum);
            sum=fmaf(a.y,w[64*s+32+l],sum);
        }
        float y=reduce(sum)+w[C];
        if(j.world==1)y+=state[k];
        if(k<3)u[k]=y;
        if(y>best){best=y;token=k;}
        if(!l)j.answers[at(j,r,t)*j.classes+k]=y;
    }
#if TOKEN_TABLE
    return token;
#else
    if(j.world==3)return tanhf(j.encoder[token*32+l]+j.encoder[j.channels*32+l]);
    auto a=j.law;
    if(j.world==1){
        double d[3],norm=0,rad=a[3];
        for(int i=0;i<3;++i){d[i]=fmin(rad,fmax(-rad,double(u[i])-a[i]));norm+=d[i]*d[i];}
        for(int i=0;i<3;++i)state[i]=float(a[i]+d[i]/fmax(1.,sqrt(norm)/rad));
    }else{
        double y=fmin(a[10],fmax(-a[10],double(u[0])));
        double m=a[0]*state[0]+a[1]*state[1]+a[4]*y;
        double v=a[2]*state[0]+a[3]*state[1]+a[5]*y;
        double scale=sqrt(fmax(1.,m*(a[6]*m+a[7]*v)+v*(a[8]*m+a[9]*v)));
        state[0]=float(m/scale);state[1]=float(v/scale);
    }
    float x=j.encoder[j.channels*32+l];
    for(int d=0;d<j.channels;++d)x=fmaf(state[d],j.encoder[32*d+l],x);
    return tanhf(x);
#endif
}


struct Packed {
    RowWeights mm[M][32];
    P b[J][32],edge[G][2][32],back[G][32];
    uint2 lt[J][32];
    P gain[A][32];
#if ADAPTIVE_CURRENT
    P kinetics[3][J][32];
#endif
};
__global__ void pack(Job j,Packed *dest){
    int l=lane(),s=threadIdx.x/32;
    if(s>=J)return;
#if ADAPTIVE_CURRENT
    #pragma unroll
    for(int k=0;k<3;k++)dest->kinetics[k][s][l]=weight(j.adapt+k*C+s*64);
#endif
    if(s<M)dest->mm[s][l]=load_rows(j.w+s*256,l);
    dest->b[s][l]=weight(j.w+(s<A?B+64*s:D+64*(s-A)));
    dest->lt[s][l]=make_uint2(pack_half2(weight(j.w+L+64*s)),pack_half2(weight(j.w+U+64*s)));
    if(s<G){
        dest->edge[s][0][l]=weight(j.w+W+128*s,64);
        dest->edge[s][1][l]=weight(j.w+W+128*s+32,64);
        dest->back[s][l]=weight(j.w+R+64*s);
    }
    if(AMPLITUDE && s<A)dest->gain[s][l]=weight(j.gain+64*s);
}

// A producer warp computes all 1984 cells. The additional warps see only
// its packed spikes and help with independent class readouts. The order of
// FMA and shuffle operations within each dot product is unchanged.
struct Votes {
    unsigned bits[64];
    float values[32];
    int ids[32];
};
__device__ __forceinline__ Feedback parallel_token(Job j,int r,int t,Votes *box,unsigned lo,unsigned hi){
    int l=lane(),w=threadIdx.x/32,n=blockDim.x/32;
    if(!w){box->bits[l]=lo;box->bits[32+l]=hi;}
    __syncthreads();
    lo=box->bits[l];hi=box->bits[32+l];
    float best=-INFINITY;
    int token=j.classes;
    for(int k=w;k<j.classes;k+=n){
        const float *a=j.reader+size_t(k)*(C+1);
        float sum=0.f;
        #pragma unroll
        for(int h=0;h<J;h++){
            unsigned v=(h<16?lo:hi)>>(h&15);
            sum=fmaf(float(v&1u),a[64*h+l],sum);
            sum=fmaf(float((v>>16)&1u),a[64*h+32+l],sum);
        }
        float y=reduce(sum)+a[C];
        if(y>best){best=y;token=k;}
        if(!l)j.answers[at(j,r,t)*j.classes+k]=y;
    }
    if(!l){box->values[w]=best;box->ids[w]=token;}
    __syncthreads();
    if(w)return 0.f;
    best=l<n?box->values[l]:-INFINITY;
    token=l<n?box->ids[l]:j.classes;
    #pragma unroll
    for(int offset=16;offset;offset>>=1){
        float other=__shfl_xor_sync(ALL,best,offset);
        int id=__shfl_xor_sync(ALL,token,offset);
        if(other>best || (other==best && id<token)){token=id;best=other;}
    }
    if(token==j.classes)token=0;
#if TOKEN_TABLE
    return token;
#else
    return tanhf(j.encoder[token*32+l]+j.encoder[j.channels*32+l]);
#endif
}

enum { FIXED, VARIABLE, CORE, COUNT, BITS, CLOSED, TEAM };
__global__ void source(Job j){
    // Real original specialization with no external packets, isolated run.
    __shared__ unsigned cache[region_snn::shared_parameter_words+region_snn::max_regions_per_block];
    if((blockIdx.x*blockDim.x+threadIdx.x)/32>=j.batch)return;
    region_snn::update<1,false,false,false>(j.w,j.z+size_t(j.batch)*C,nullptr,j.answers,j.z,
                                            j.ticks,0,nullptr,cache);
}

template<int Kind>
__global__ void step(Job j,const Packed *__restrict__ p){
    constexpr bool bare=Kind==FIXED || Kind==VARIABLE;
    constexpr bool literal=Kind==FIXED || (CONSTANT_LIF && !bare);
    constexpr bool final_state=bare || Kind==CORE;
    constexpr bool use_amplitude=AMPLITUDE && !bare;
    constexpr int order[]={CELL_ORDER};
    __shared__ uint2 dyn[literal?1:J*32];
    __shared__ unsigned amp[use_amplitude?A*32:1];
    constexpr bool adaptive=ADAPTIVE_CURRENT && (Kind==COUNT || Kind==BITS || Kind==CLOSED || Kind==TEAM);
#if ADAPTIVE_CURRENT
#if VECTOR_LAW
    // One aligned word of four half2 pairs per lane and update. Keep
    // coefficients close to the update that consumes them, never all 31.
    __shared__ uint4 joint[J*32];
    if constexpr(adaptive){
        for(int i=threadIdx.x;i<32*J;i+=blockDim.x){
            int s=i/32,lane_id=lane();
            joint[i]=make_uint4(pack_half2(p->kinetics[0][s][lane_id]),
                                pack_half2(p->kinetics[1][s][lane_id]),
                                pack_half2(p->kinetics[2][s][lane_id]),
                                pack_half2(p->b[s][lane_id]));
        }
        __syncthreads();
    }
#else
    __shared__ unsigned law[4][J*32];
    if constexpr(adaptive){
        for(int i=threadIdx.x;i<32*J;i+=blockDim.x){
            #pragma unroll
            for(int k=0;k<3;k++)law[k][i]=pack_half2(p->kinetics[k][i/32][lane()]);
            law[3][i]=pack_half2(p->b[i/32][lane()]);
        }
        __syncthreads();
    }
    auto delayed=[&](int k,int h){
        unsigned a;
        unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(&law[k][32*h+lane()]));
        asm volatile("ld.shared.u32 %0,[%1];":"=r"(a):"r"(addr):"memory");
        return unpack_half2(a);
    };
    #endif
    P slow[J]={};
#endif
    constexpr bool team=Kind==TEAM;
    __shared__ Votes votes;
    int l=lane(),r=team?blockIdx.x:(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if constexpr(!literal || use_amplitude){
        if constexpr(!literal)for(int i=threadIdx.x;i<J*32;i+=blockDim.x)dyn[i]=p->lt[i/32][l];
        if constexpr(use_amplitude){
            for(int i=threadIdx.x;i<A*32;i+=blockDim.x)amp[i]=pack_half2(p->gain[i/32][l]);
        }
        __syncthreads();
    }
    if(r>=j.batch)return;
    RowWeights row[M];
    P bias[J],edge[G][2],back[G];
    #pragma unroll
    for(int m=0;m<M;++m)row[m]=p->mm[m][l];
    #pragma unroll
    for(int s=0;s<J;++s)if constexpr(!adaptive)bias[s]=p->b[s][l];
    auto parameters=[&](int s){
#if ADAPTIVE_CURRENT && VECTOR_LAW
        if constexpr(adaptive){
            uint4 a;
            unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(joint+32*s+l));
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3},[%4];"
                       :"=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w):"r"(addr):"memory");
            return a;
        }
#elif ADAPTIVE_CURRENT
        if constexpr(adaptive)return make_uint4(0,0,0,pack_half2(delayed(3,s)));
#endif
        return make_uint4(0,0,0,pack_half2(bias[s]));
    };
    #pragma unroll
    for(int g=0;g<G;++g){
        edge[g][0]=p->edge[g][0][l];edge[g][1]=p->edge[g][1][l];back[g]=p->back[g][l];
    }
    P v[J]={},sp[J]={};
    unsigned count[J]={};
    float state[3]={};Feedback initial=0;
    if constexpr(Kind==CLOSED || team){
        if(j.world!=3)for(int k=0;k<j.channels;++k)state[k]=j.initial[r*j.channels+k];
#if !TOKEN_TABLE
        initial=j.x[r*32+l];
#endif
    }
    #pragma unroll 1
    for(int t=0;t<j.ticks;++t){
        unsigned lo=0,hi=0;
        if(!team || threadIdx.x<32){
        P drive=__float2half2_rn(0.f);
#if TOKEN_TABLE
        const P *incoming=t?j.token_drive+size_t(initial)*units:j.first_drive+size_t(r)*units;
        unsigned bits=__ballot_sync(ALL,l<region_snn::portal_lanes && (pack_half2(sp[A])&65535u));
        drive=__float2half2_rn(__popc(bits)*j.portal);
        auto current=[&](int h){return __hadd2(drive,incoming[(h%groups)*32+l]);};
#elif INPUT_BANKS
        cell_law::Input<Kind==CLOSED || team> feed;
        if constexpr(!bare){
            unsigned bits=__ballot_sync(ALL,l<region_snn::portal_lanes && (pack_half2(sp[A])&65535u));
            feed.start(j.x,j.mix,INPUT_BANKS,at(j,r,t),l,initial,__popc(bits)*j.portal);
        }
        auto current=[&](int h){return bare?drive:feed.get(h);};
#else
        if constexpr(!bare){
            float x=(Kind==CLOSED || team)?initial:j.x[at(j,r,t)*32+l];
            unsigned bits=__ballot_sync(ALL,l<region_snn::portal_lanes && (pack_half2(sp[A])&65535u));
            drive=__hadd2(__float2half2_rn(__popc(bits)*j.portal),__floats2half2_rn(x,-x));
        }
        auto current=[&](int){return drive;};
#endif
        auto update=[&](int h,P input,uint4 params){
            P leak=__float2half2_rn(FAST_LIF_LEAK),threshold=__float2half2_rn(1.f);
            if constexpr(!literal){
                unsigned a,b;
                unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(dyn+h*32+l));
                asm volatile("ld.shared.v2.u32 {%0,%1},[%2];":"=r"(a),"=r"(b):"r"(addr):"memory");
                leak=unpack_half2(a);threshold=unpack_half2(b);
            }
#if ADAPTIVE_CURRENT
            if constexpr(adaptive)input=__hsub2(input,slow[h]);
#endif
            P value=__hfma2(leak,v[h],input);
            unsigned f=__hge2_mask(value,threshold);
            sp[h]=unpack_half2(f&0x3c003c00u);
            if constexpr(CELL_RESET==2)v[h]=__hfma2(__hneg2(threshold),sp[h],value);
            else v[h]=unpack_half2(pack_half2(value)&~f);
#if ADAPTIVE_CURRENT
            if constexpr(adaptive){
#if VECTOR_LAW
                P q=__hmul2(unpack_half2(params.x),slow[h]);
                q=__hfma2(unpack_half2(params.z),sp[h],q);
                slow[h]=__hfma2(unpack_half2(params.y),CELL_RESET==1?v[h]:value,q);
#else
                P q=__hmul2(delayed(0,h),slow[h]);
                q=__hfma2(delayed(2,h),sp[h],q);
                slow[h]=__hfma2(delayed(1,h),CELL_RESET==1?v[h]:value,q);
#endif
            }
#endif
            if constexpr(Kind==COUNT)count[h]+=f&0x00010001u;
            if constexpr(Kind==BITS || Kind==CLOSED || team){
                unsigned x=(f&0x00010001u)<<(h&15);
                if(h<16)lo|=x;else hi|=x;
            }
        };
        P old[G];
        #pragma unroll
        for(int g=0;g<G;++g){
            int u=region_snn::tensor_slot<1>(g);
            old[g]=sp[A+g];
            uint4 par=parameters(A+g);
            P y=__hadd2(unpack_half2(par.w),current(A+g));
            y=__hfma2(edge[g][0],sp[u],y);
            y=__hfma2(edge[g][1],sp[u+2],y);
            update(A+g,y,par);
        }
        // Follow the selected cycle, keeping exactly two words across the wrap.
        P first=sp[2*order[0]],second=sp[2*order[0]+1];
        #pragma unroll
        for(int i=0;i<M;++i){
            int m=order[i],src=order[(i+1)%M];
            P a=i==M-1?first:sp[2*src],b=i==M-1?second:sp[2*src+1];
            if constexpr(use_amplitude){
                a=__hmul2(a,unpack_half2(amp[64*src+l]));
                b=__hmul2(b,unpack_half2(amp[64*src+32+l]));
            }
            SpikeTile z={{pack_half2(a),pack_half2(b)}};
            uint4 left=parameters(2*m),right=parameters(2*m+1);
            SpikeTile acc={{left.w,right.w}};
            add_half_synapses(acc,row[m],z);
            #pragma unroll
            for(int k=0;k<2;++k){
                int h=2*m+k;
                P q=unpack_half2(acc.b[k]);
                if(h<G)q=__hfma2(back[h],old[h],q);
                update(h,__hadd2(q,current(h)),k?right:left);
            }
        }
        if constexpr(Kind==BITS){
            unsigned *dst=j.z+at(j,r,t)*64+l;
            dst[0]=lo;dst[32]=hi;
        }
        if constexpr(Kind==CLOSED)initial=advance(j,r,t,state,lo,hi);
        }
        if constexpr(team)initial=parallel_token(j,r,t,&votes,lo,hi);
    }
    if constexpr(final_state || Kind==COUNT){
        #pragma unroll
        for(int h=0;h<J;++h){
            size_t a=size_t(r)*C+64*h+l;
            if constexpr(Kind==COUNT){
                float norm=rsqrtf(float(j.ticks));
                j.answers[a]=float(count[h]&65535u)*norm;j.answers[a+32]=float(count[h]>>16)*norm;
            }else{
                j.answers[a]=__half2float(__low2half(v[h]));j.answers[a+32]=__half2float(__high2half(v[h]));
                j.z[a]=(pack_half2(sp[h])&65535u)!=0;j.z[a+32]=(pack_half2(sp[h])>>16)!=0;
            }
        }
    }
}

// Decode one output in one warp directly from 2 x uint32 per source lane.
// No [batch,time,1984] array of FP32 features in this path.
__global__ void decode(Job j){
    size_t i=(size_t(blockIdx.x)*blockDim.x+threadIdx.x)/32;
    if(i>=size_t(j.batch)*j.ticks*j.classes)return;
    int l=lane(),k=i%j.classes;
    auto q=j.z+(i/j.classes)*64+l;
    auto w=j.reader+size_t(k)*(C+1);
    unsigned a=q[0],b=q[32];
    float value=0.f;
    #pragma unroll
    for(int h=0;h<J;++h){
        unsigned pair=(h<16?a:b)>>(h&15);
        value=fmaf(float(pair&1u),w[64*h+l],value);
        value=fmaf(float((pair>>16)&1u),w[64*h+32+l],value);
    }
    value=reduce(value)+w[C];
    if(!l)j.answers[i]=value;
}
using Entry=const void*;
Entry get(int k){
    switch(k){
#if !SINGLE_JOB
        case 0:return (Entry)source;
        case 1:return (Entry)step<FIXED>;
        case 2:return (Entry)step<VARIABLE>;
        case 3:return (Entry)step<CORE>;
#endif
#if !SINGLE_JOB || SINGLE_JOB==4
        case 4:return (Entry)step<COUNT>;
#endif
#if !SINGLE_JOB || SINGLE_JOB==5
        case 5:return (Entry)step<BITS>;
#endif
#if !SINGLE_JOB || SINGLE_JOB==6 || SINGLE_JOB==8
        case 6:return (Entry)step<CLOSED>;
#endif
        case 7:return (Entry)decode;
#if ENABLE_TEAM
        case 8:return (Entry)step<TEAM>;
#endif
        default:return nullptr;
    }
}
} // namespace resident

using namespace resident;
#define CHECK(x) do {auto e=(x);if(e!=cudaSuccess)return int(e);}while(0)
extern "C" int size_res(){return sizeof(Packed);}
extern "C" int prep_res(Job* j,Packed* dst,cudaStream_t stream){
#if ADAPTIVE_CURRENT
    if(!j->adapt)return int(cudaErrorInvalidValue);
#endif
    pack<<<1,J*32,0,stream>>>(*j,dst);
    return cudaGetLastError();
}
extern "C" int layout_res(int k,int count,int sm,int *a){
    auto fn=get(k);
    cudaFuncAttributes f{};
    CHECK(cudaFuncGetAttributes(&f,fn));
    int limit=std::min(f.maxThreadsPerBlock,k==0?region_snn::block_threads:1024);
    int warp=0,best=0,fill=0,rounds=0,waste=0,capacity=0;
    for(int n=32;n<=limit;n+=32){
        int blocks=0;
        CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,fn,n,0));
        if(!blocks)continue;
        int w=n/32;
        int grid=(count+w-1)/w;
        int waves=(grid+blocks*sm-1)/(blocks*sm);
        int used=std::min(grid,sm),extra=grid*w-count;
        capacity=std::max(capacity,blocks*w);
        // A short workload spreads over SMs first. For a full wave avoid
        // launching an extra wave, then reduce idle lanes and share setup.
        if(!warp || waves<rounds || (waves==rounds && (used>fill || (used==fill &&
           (extra<waste || (extra==waste && blocks*w>=best)))))){
            rounds=waves;fill=used;warp=w;waste=extra;best=blocks*w;
        }
    }
    if(!warp)return int(cudaErrorInvalidConfiguration);
    int v[]={warp*32,best,capacity,f.numRegs,int(f.localSizeBytes),int(f.sharedSizeBytes),rounds};
    std::copy_n(v,7,a);
    return 0;
}
#if TOKEN_TABLE
extern "C" int prepare_tokens(Job *j,cudaStream_t st){
    if(j->world!=3 || j->classes!=j->channels || !j->mix || !j->token_drive)
        return int(cudaErrorInvalidValue);
    precompute<false><<<j->classes*groups,32,0,st>>>(*j);
    return int(cudaGetLastError());
}
#endif
extern "C" int launch_res(Job* j,Packed *p,int k,int block,cudaStream_t st){
#if ADAPTIVE_CURRENT
    if(k<4)return int(cudaErrorNotSupported);
#endif
#if INPUT_BANKS
    if(!j->mix && k!=7)return int(cudaErrorInvalidValue);
#endif
#if TOKEN_TABLE
    if((k!=6 && k!=8) || j->world!=3 || j->classes!=j->channels || !j->first_drive)
        return int(cudaErrorInvalidValue);
    precompute<true><<<j->batch*groups,32,0,st>>>(*j);
    CHECK(cudaGetLastError());
#endif
    int count=j->batch*(k==7?j->ticks*j->classes:1);
    if(count<=0 || block<32 || block%32)return int(cudaErrorInvalidConfiguration);
    if(k==8){
        if(j->world!=3 || j->classes!=j->channels || j->classes<1)return int(cudaErrorInvalidValue);
        void *args[]={j,&p};
        return int(cudaLaunchKernel(get(k),dim3(j->batch),dim3(block),args,0,st));
    }
    if(k==4 && j->ticks>65535)return int(cudaErrorInvalidValue);
    if(k==0 && block>region_snn::block_threads)return int(cudaErrorInvalidConfiguration);
    void *args[]={j,&p};
    return int(cudaLaunchKernel(get(k),dim3((count+block/32-1)/(block/32)),dim3(block),args,0,st));
}

#if ENABLE_TEAM
extern "C" int layout_team(int records,int classes,int sms,int *a){
    auto fn=get(8);
    cudaFuncAttributes f{};
    CHECK(cudaFuncGetAttributes(&f,fn));
    int selected=0,cost=0,active=0,waves=0;
    for(int w=1;w<=std::min(classes,f.maxThreadsPerBlock/32);++w){
        int blocks=0;
        CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,fn,32*w,0));
        if(!blocks)continue;
        int rounds=(records+sms*blocks-1)/(sms*blocks);
        int work=rounds*((classes+w-1)/w);
        if(!selected || work<cost){
            cost=work;active=blocks;selected=w;waves=rounds;
        }
    }
    if(!selected)return int(cudaErrorInvalidConfiguration);
    int v[]={selected*32,active*selected,active,f.numRegs,int(f.localSizeBytes),int(f.sharedSizeBytes),waves};
    std::copy_n(v,7,a);
    return 0;
}
#endif
