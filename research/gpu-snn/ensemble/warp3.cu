// SPDX-License-Identifier: Apache-2.0
// One stand-alone, one-region hybrid warp per example. W is shared by all replicas.
// No time loop on the Python side, including the three closed trajectories.
#include "region_snn_device.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#if CELL_STUDY
#include "neuron_laws.cuh"
#endif

namespace one {
using namespace fast_warp;
using H = __half;
using P = __half2;
constexpr int M=region_snn::tiles, F=region_snn::groups, C=region_snn::cells;
constexpr int N=C/32, A=M*4, B=256*M, W=B+128*M, D=W+64*F, R=D+32*F;
constexpr int L=R+32*F, U=L+C, NP=U+C, J=(N/2);
constexpr unsigned ALL=0xffffffffu;
static_assert(M==12 && F==14 && C==1984 && region_snn::inputs==2 && L==6400);
static_assert(region_snn::tensor_fanin==16 && !region_snn::clique);
struct Job {
    const float *w,*x;                 // [NP], [B,T,32] after input projection
    unsigned *z;                       // [B,T,62] packed spike words
    H *v,*snap;                        // pre-reset voltages, checkpoint boundaries
    const float *err;                  // dL/d spike, global or local, unnormalised
    float *delta,*carry,*g,*dx;        // bounded adjoint, persistent boundary, replica grads, current gradients
    const float *encoder,*reader,*initial;
    const double *law;
    float *answers;
    int batch,ticks,seg,terminal,mode,world,channels,classes;
    float portal;
    const int *ring;                   // [target -> source, source -> target] 12 + 12
    const float *gain;                 // presynaptic multipliers on the MMA path only
    float *dgain;                      // one partial derivative per replica and Tensor cell
#if ADAPTIVE_CURRENT
    const float *adapt;                // [rho, membrane, spike] per neuron
    H *trace;                          // pre-tick current, training only
    float *dcurrent,*dadapt;           // across segments and replica gradients
#if CELL_STUDY
    const float *mix;
    int banks,rule,box; // hard / post-reset feedback / subtractive reset
#endif
#endif
};
enum { FROZEN, INPUT, FULL, REPLAY, CUT, EPROP, LOCAL, GENETIC };
__device__ __forceinline__ size_t at(Job j,int r,int t){return size_t(r)*j.ticks+t;}
__device__ __forceinline__ int lane(){return threadIdx.x&31;}
__device__ __forceinline__ int first(int q){return (q<A?B:D-A*32)+32*q;}
__device__ __forceinline__ float reduce(float x){
    #pragma unroll
    for(int d=16;d;d>>=1)x+=__shfl_xor_sync(ALL,x,d);
    return x;
}
__device__ __forceinline__ P pair_at(const H *v,int q){
    return __halves2half2(v[32*q+lane()],v[32*(q+1)+lane()]);
}
__device__ __forceinline__ P weight(const float *w,int stride=32){
    return __floats2half2_rn(w[lane()],w[lane()+stride]);
}
__device__ __forceinline__ P firing(P v,P th){return __hge2(v,th);}
__device__ __forceinline__ P reset(P v,P th){
    return unpack_half2(pack_half2(v)&~__hge2_mask(v,th));
}
__device__ __forceinline__ float phi(float u,float threshold){
    // Unit-mass fast sigmoid derivative, scale set by the cell's threshold.
    float d=threshold+fabsf(u-threshold);
    return 0.5f*threshold/(d*d);
}
__device__ __forceinline__ float spike(Job j,int r,int t,int q,int ln){
    return t<0 ? 0.f : float((j.z[at(j,r,t)*N+q]>>ln)&1u);
}
struct Bank {
    RowWeights mm[M][32];
    P b[J][32],leak[J][32],th[J][32],edges[F/2][2][32],back[F/2][32];
};
__device__ __forceinline__ void populate(Bank &p,const float *w){
    for(int i=threadIdx.x;i<32*M;i+=blockDim.x) p.mm[i/32][lane()]=load_rows(w+(i/32)*256,lane());
    for(int i=threadIdx.x;i<32*J;i+=blockDim.x){
        int s=i/32, l=lane();
        p.b[s][l]=weight(w+first(2*s));
        p.leak[s][l]=weight(w+L+64*s);
        p.th[s][l]=weight(w+U+64*s);
        if(s<F/2){
            #pragma unroll
            for(int k=0;k<2;++k)p.edges[s][k][l]=weight(w+W+128*s+32*k,64);
            p.back[s][l]=weight(w+R+64*s);
        }
    }
    __syncthreads();
}

// One decision modifies the next input. Do not read later observations.
__device__ __noinline__ float advance(Job j,int r,int t,float *state){
    int l=lane(),token=0;
    float best=-INFINITY,u[3]={};
    for(int k=0;k<j.classes;++k){
        const float *w=j.reader+size_t(k)*(C+1);
        float sum=0.f;
        #pragma unroll 1
        for(int s=0;s<J;++s){
            float2 a={spike(j,r,t,2*s,l),spike(j,r,t,2*s+1,l)};
            sum=fmaf(a.x,w[64*s+l],sum);
            sum=fmaf(a.y,w[64*s+32+l],sum);
        }
        float y=reduce(sum)+w[C];
        if(j.world==1)y+=state[k];
        if(k<3)u[k]=y;
        if(y>best){best=y;token=k;}
        if(!l)j.answers[at(j,r,t)*j.classes+k]=y;
    }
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
}

// Direct addressing is retained for the original ring. During address search
// the previous words are already materialized for backpropagation. Dynamic
// indexing into sp[] here would make a register array escape into local memory.
__device__ __forceinline__ P from_history(Job j,int r,int t,int q){
    return __floats2half2_rn(spike(j,r,t,q,lane()),spike(j,r,t,q+1,lane()));
}
template<bool World,bool Replay>
__global__ void run(Job j,int lo,int hi){
    __shared__ Bank p;
#if ADAPTIVE_CURRENT
    __shared__ P kinetics[3][J][32];
    for(int i=threadIdx.x;i<J*32;i+=blockDim.x){
        #pragma unroll
        for(int k=0;k<3;++k)kinetics[k][i/32][lane()]=weight(j.adapt+k*C+64*(i/32));
    }
    P slow[J]={};
#endif
    populate(p,j.w);
    int r=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=lane();
    if(r>=j.batch)return;
    P v[J]={},sp[J]={};
    int ns=(j.ticks+j.seg-1)/j.seg;
    if(Replay && lo){
        const H* state=j.snap+(size_t(r)*ns+lo/j.seg-1)*C;
        #pragma unroll
        for(int h=0;h<J;++h){
            P a=pair_at(state,2*h);
            v[h]=reset(a,p.th[h][l]);
            sp[h]=firing(a,p.th[h][l]);
        }
    }
    float state[3]={},drive0=0;
    if constexpr(World){
        if(j.world!=3)for(int d=0;d<j.channels;++d)state[d]=j.initial[r*j.channels+d];
        drive0=j.x[r*32+l];
    }
    #pragma unroll 1
    for(int t=lo;t<hi;++t){
#if !CELL_STUDY
        float x=World ? drive0 : j.x[at(j,r,t)*32+l];
#endif
        unsigned fired=__ballot_sync(ALL,l<region_snn::portal_lanes && (pack_half2(sp[A/2])&65535u));
#if CELL_STUDY
        cell_law::Input<World> feed;
        feed.start(j.x,j.mix,j.banks,at(j,r,t),l,drive0,__popc(fired)*j.portal);
        auto input=[&](int h){return feed.get(h);};
#else
        P in=__hadd2(__float2half2_rn(__popc(fired)*j.portal),__floats2half2_rn(x,-x));
        auto input=[&](int){return in;};
#endif
        P a[J];
        #pragma unroll
        for(int m=0;m<M;++m){
            int src=region_snn::next_tile<1>(m);
            P left=sp[2*src],right=sp[2*src+1];
            if(j.ring){
                src=j.ring[m];
                left=from_history(j,r,t-1,4*src);
                right=from_history(j,r,t-1,4*src+2);
            }
            if(j.gain){
                left=__hmul2(left,weight(j.gain+128*src));
                right=__hmul2(right,weight(j.gain+128*src+64));
            }
            SpikeTile source={{pack_half2(left),pack_half2(right)}};
            SpikeTile sum={{pack_half2(p.b[2*m][l]),pack_half2(p.b[2*m+1][l])}};
            add_half_synapses(sum,p.mm[m][l],source);
            a[2*m]=unpack_half2(sum.b[0]);a[2*m+1]=unpack_half2(sum.b[1]);
        }
        #pragma unroll
        for(int g=0;g<F/2;++g){
            constexpr int base=A/2;
            int s=region_snn::tensor_slot<1>(g);
            P q=__hadd2(p.b[base+g][l],input(base+g));
            q=__hfma2(p.edges[g][0][l],sp[s],q);
            q=__hfma2(p.edges[g][1][l],sp[s+2],q);
            a[base+g]=q;
            a[s]=__hfma2(p.back[g][l],sp[base+g],a[s]);
        }
        H *tape=nullptr;
        if constexpr(!World){
            if(Replay)tape=j.v+(size_t(r)*j.seg+(t-lo))*C;
            else if(j.mode==REPLAY){
                if((t+1)%j.seg==0 && t+1<hi)tape=j.snap+(size_t(r)*ns+t/j.seg)*C;
            }else if(j.v)tape=j.v+at(j,r,t)*C;
        }
        #pragma unroll
        for(int h=0;h<J;++h){
            P current=h<A/2?__hadd2(a[h],input(h)):a[h];
#if ADAPTIVE_CURRENT
            if(j.trace){
                H *a=j.trace+at(j,r,t)*C+h*64+l;
                a[0]=__low2half(slow[h]);a[32]=__high2half(slow[h]);
            }
            current=__hsub2(current,slow[h]);
#endif
            P pre=__hfma2(p.leak[h][l],v[h],current);
            sp[h]=firing(pre,p.th[h][l]);
            v[h]=reset(pre,p.th[h][l]);
#if CELL_STUDY
            if(j.rule==2)v[h]=__hfma2(__hneg2(p.th[h][l]),sp[h],pre);
#endif
#if ADAPTIVE_CURRENT
            P next=__hmul2(kinetics[0][h][l],slow[h]);
            next=__hfma2(kinetics[2][h][l],sp[h],next);
#if CELL_STUDY
            slow[h]=__hfma2(kinetics[1][h][l],j.rule==1?v[h]:pre,next);
#else
            slow[h]=__hfma2(kinetics[1][h][l],pre,next);
#endif
#endif
            if constexpr(!World){
                if(tape){tape[h*64+l]=__low2half(pre);tape[h*64+32+l]=__high2half(pre);}
                if constexpr(!Replay){
                    unsigned b=pack_half2(sp[h]);
                    unsigned m0=__ballot_sync(ALL,b&65535u),m1=__ballot_sync(ALL,b>>16);
                    if(!l){j.z[at(j,r,t)*N+2*h]=m0;j.z[at(j,r,t)*N+2*h+1]=m1;}
                }
            }
        }
        if constexpr(!World && !Replay){ if(j.ring)__syncwarp(); }
        if constexpr(World){
            // Pass register fragments explicitly through the published word layout.
            #pragma unroll
            for(int h=0;h<J;++h){
                unsigned b=pack_half2(sp[h]);
                unsigned m0=__ballot_sync(ALL,b&65535u),m1=__ballot_sync(ALL,b>>16);
                if(!l){j.z[at(j,r,t)*N+2*h]=m0;j.z[at(j,r,t)*N+2*h+1]=m1;}
            }
            __syncwarp();
            drive0=advance(j,r,t,state);
        }
    }
}

// C and B in the native instruction differ by two 8x8 transposes.
// Apply the same involution before and after W^T on the reverse path.
__device__ __forceinline__ P transpose(P v){
    int l=lane(),r=8*(l&3)+l/8;
    unsigned x=pack_half2(v);
    unsigned a=__shfl_sync(ALL,x,r),b=__shfl_sync(ALL,x,r+4);
    int shift=((l/4)&1)*16;
    return unpack_half2(((a>>shift)&65535u)|((b>>shift)<<16));
}
__device__ __forceinline__ void transpose(float x,float y,float& a,float& b){
    int l=lane(),r=8*(l&3)+l/8;
    float x0=__shfl_sync(ALL,x,r),y0=__shfl_sync(ALL,y,r);
    float x1=__shfl_sync(ALL,x,r+4),y1=__shfl_sync(ALL,y,r+4);
    a=((l/4)&1)?y0:x0;b=((l/4)&1)?y1:x1;
}
__device__ __forceinline__ float f16(float x){return __half2float(__float2half_rn(x));}
__device__ __forceinline__ float signal(Job j,int r,int t,int i){
    return j.err[(j.terminal ? size_t(r):at(j,r,t))*C+i];
}

template<bool Diagonal>
__global__ void reverse(Job j,int lo,int hi){
    __shared__ RowWeights tr[M][32];
    __shared__ float w[NP-B];
#if ADAPTIVE_CURRENT
    __shared__ H kinetics[3*C];
    for(int i=threadIdx.x;i<3*C;i+=blockDim.x)kinetics[i]=__float2half_rn(j.adapt[i]);
    float dw[N]={};
#endif
    int l=lane(),r=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if constexpr(!Diagonal){
        for(int m=threadIdx.x/32;m<M;m+=blockDim.x/32){
            RowWeights a;
            #pragma unroll
            for(int p=0;p<4;++p){
                int row=l/4+8*(p&1),k=2*(l&3)+8*(p/2);
                auto s=j.w+256*m+16*k+row;
                a.a[p]=pack_half2(__floats2half2_rn(s[0],s[16]));
            }
            tr[m][l]=a;
        }
    }
    for(int i=threadIdx.x;i<NP-B;i+=blockDim.x)w[i]=f16(j.w[B+i]);
    __syncthreads();
    if(r>=j.batch)return;
    // Separate derivative with respect to post-reset voltage and to emitted spike.
    float dv[N]={},ds[N]={};
    float *keep=j.carry+size_t(r)*2*C;
    if(hi<j.ticks && j.mode!=CUT){
        #pragma unroll
        for(int q=0;q<N;++q){
            dv[q]=keep[32*q+l];
#if ADAPTIVE_CURRENT
            dw[q]=j.dcurrent[size_t(r)*C+32*q+l];
#endif
            if constexpr(!Diagonal)ds[q]=keep[C+32*q+l];
        }
    }
    auto grad=j.g+size_t(r)*NP;
    #pragma unroll 1
    for(int t=hi-1;t>=lo;--t){
        const H *v=j.v+(j.mode==REPLAY?size_t(r)*j.seg+t-lo:at(j,r,t))*C;
        float *delta=j.delta+(size_t(r)*j.seg+t-lo)*C;
        float incoming=0,feedback=0;
#if CELL_STUDY
        float part[4]={};
#endif
        #pragma unroll
        for(int q=0;q<N;++q){
            int i=q*32+l;
            float th=w[U-B+i],a=__half2float(v[i]);
            float e=signal(j,r,t,i)+(Diagonal?0:ds[q]);
#if ADAPTIVE_CURRENT
            float g=dw[q];
            e=fmaf(__half2float(kinetics[2*C+i]),g,e);
#endif
#if CELL_STUDY
            // rule 2 subtracts theta times the emitted spike. The gate
            // remains differentiable through the specified surrogate.
            bool fired=a>=th;
            if(j.rule==2)e=fmaf(-th,dv[q],e);
            float shape=j.box?((a>0.5f*th && a<=1.5f*th)?1.f/th:0.f):phi(a,th);
            float d=e*shape;
            float b=d+((j.rule==2 || !fired)?dv[q]:0.f);
            float membrane=(j.rule==1 && fired)?0.f:a;
            if(j.rule!=1 || !fired)b=fmaf(__half2float(kinetics[C+i]),g,b);
            if(j.rule==2 && fired)grad[U+i]-=dv[q];
#else
            float d=e*phi(a,th);
            float b=d+(a>=th?0.f:dv[q]);
#if ADAPTIVE_CURRENT
            float membrane=a;
            b=fmaf(__half2float(kinetics[C+i]),g,b);
#endif
#endif
#if ADAPTIVE_CURRENT
            dw[q]=fmaf(__half2float(kinetics[i]),g,-b);
            // The previous slow state influences the drive with sign -1.
            float *aux=j.dadapt+size_t(r)*3*C+i;
            aux[0]=fmaf(g,__half2float(j.trace[at(j,r,t)*C+i]),aux[0]);
            aux[C]=fmaf(g,membrane,aux[C]);
            aux[2*C]=fmaf(g,float(a>=th),aux[2*C]);
#endif
            if constexpr(!Diagonal){
                if(j.mode!=INPUT)grad[U+i]-=d;
                delta[i]=b;
                feedback+=b;
            }
            dv[q]=b*w[L-B+i];
#if CELL_STUDY
            float signed_drive=(q&1)?-b:b;
            if(j.banks==N)j.dx[at(j,r,t)*C+i]=signed_drive;
            else if(j.banks==4)part[q&3]+=signed_drive;
            else incoming+=signed_drive;
#else
            incoming+=(q&1)?-b:b;
#endif
            ds[q]=0.f;
        }
#if CELL_STUDY
        if(j.banks==4){
            #pragma unroll
            for(int i=0;i<4;++i)j.dx[at(j,r,t)*128+i*32+l]=part[i];
        }else if(j.banks==1)j.dx[at(j,r,t)*32+l]=incoming;
#else
        j.dx[at(j,r,t)*32+l]=incoming;
#endif
        if constexpr(!Diagonal){
            float portal=reduce(feedback)*j.portal;
            #pragma unroll
            for(int i=0;i<M;++i){
                // Index gradients by source to keep ds[] static in registers.
                constexpr int last=M-1;
                int m=j.ring?j.ring[M+i]:(i?i-1:last);
                const float* d=delta+128*m+l;
                SpikeTile x={{
                    pack_half2(transpose(__floats2half2_rn(d[0],d[32]))),
                    pack_half2(transpose(__floats2half2_rn(d[64],d[96])))}};
                float out[4]={};
                add_synapses(out,tr[m][l],x);
                int src=4*i;
                transpose(out[0],out[1],ds[src],ds[src+1]);
                transpose(out[2],out[3],ds[src+2],ds[src+3]);
                if(j.gain){
                    #pragma unroll
                    for(int k=0;k<4;++k){
                        int q=src+k,idx=q*32+l;
                        j.dgain[size_t(r)*A*32+idx]+=ds[q]*spike(j,r,t-1,q,l);
                        ds[q]*=f16(j.gain[idx]);
                    }
                }
            }
            #pragma unroll
            for(int g=0;g<F;++g){
                int i=(A+g)*32+l;
                float a=delta[i];
                ds[g]=fmaf(w[W-B+g*64+l],a,ds[g]);
                ds[g+4]=fmaf(w[W-B+g*64+32+l],a,ds[g+4]);
                ds[A+g]=w[R-B+32*g+l]*delta[g*32+l];
            }
            if(l<region_snn::portal_lanes)ds[A]+=portal;
        }
    }
    if(lo && j.mode!=CUT){
        #pragma unroll
        for(int q=0;q<N;++q){
            keep[q*32+l]=dv[q];
#if ADAPTIVE_CURRENT
            j.dcurrent[size_t(r)*C+q*32+l]=dw[q];
#endif
            if constexpr(!Diagonal)keep[C+q*32+l]=ds[q];
        }
    }
}

// A partial gradient per replica. dW = sum_t D_t B_{t-1}^T.
// Fuse two consecutive times into the k=16 axis, split the 16 output
// columns across two m16n8k16 MMA with FP32 accumulation.
__global__ void tensor_grad(Job j,int lo,int hi){
    int a=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=lane(),r=a/M,m=a%M;
    if(r>=j.batch)return;
    int src=4*(j.ring?j.ring[m]:region_snn::next_tile<1>(m)),row=l/4,col=2*(l&3);
    float *dst=j.g+size_t(r)*NP+256*m;
    float acc[2][4];
    #pragma unroll
    for(int p=0;p<2;++p)
        #pragma unroll
        for(int k=0;k<4;++k)acc[p][k]=dst[(row+8*(k/2))*16+8*p+col+(k&1)];
    #pragma unroll 1
    for(int t=lo;t<hi;t+=2){
        RowWeights u;
        SpikeTile y[2];
        #pragma unroll
        for(int b=0;b<2;++b){
            bool real=t+b<hi;
            int q=t+b;
            if(real){
                auto d=j.delta+(size_t(r)*j.seg+q-lo)*C+128*m+l;
                u.a[2*b]=pack_half2(__floats2half2_rn(d[0],d[32]));
                u.a[2*b+1]=pack_half2(__floats2half2_rn(d[64],d[96]));
            }else{u.a[2*b]=u.a[2*b+1]=0;}
            #pragma unroll
            for(int p=0;p<2;++p){
                int i=src+2*p+(row&1),ln=4*col+row/2;
                float s0=real?spike(j,r,q-1,i,ln):0;
                float s1=real?spike(j,r,q-1,i,ln+4):0;
                if(j.gain){
                    s0*=j.gain[32*i+ln];
                    s1*=j.gain[32*i+ln+4];
                }
                y[p].b[b]=pack_half2(__floats2half2_rn(s0,s1));
            }
        }
        add_synapses(acc[0],u,y[0]);add_synapses(acc[1],u,y[1]);
    }
    #pragma unroll
    for(int p=0;p<2;++p)
        #pragma unroll
        for(int k=0;k<4;++k)dst[(row+8*(k/2))*16+8*p+col+(k&1)]=acc[p][k];
}
__device__ __forceinline__ float prior(Job j,int r,int t,int lo,int i,float threshold){
    if(!t)return 0.f;
    const H* p;
    if(j.mode==REPLAY && t==lo){
        int ns=(j.ticks+j.seg-1)/j.seg;
        p=j.snap+(size_t(r)*ns+lo/j.seg-1)*C;
    }else p=j.v+(j.mode==REPLAY?size_t(r)*j.seg+t-lo-1:at(j,r,t-1))*C;
    float y=__half2float(p[i]);
#if CELL_STUDY
    if(j.rule==2 && y>=threshold)return f16(y-threshold);
#endif
    return y<threshold?y:0.f;
}
__global__ void axial_grad(Job j,int lo,int hi){
    int a=blockIdx.x*blockDim.x+threadIdx.x,r=a/C,i=a%C,l=i%32,q=i/32;
    if(r>=j.batch)return;
    float th=f16(j.w[U+i]);
    float *g=j.g+size_t(r)*NP;
    float bias=0,leak=0,g0=0,g1=0;
    for(int t=lo;t<hi;++t){
        float d=j.delta[(size_t(r)*j.seg+t-lo)*C+i];
        bias+=d;
        leak=fmaf(d,prior(j,r,t,lo,i,th),leak);
        if(q>=A){
            g0=fmaf(d,spike(j,r,t-1,q-A,l),g0);
            g1=fmaf(d,spike(j,r,t-1,q-A+4,l),g1);
        }else if(q<F)g0=fmaf(d,spike(j,r,t-1,A+q,l),g0);
    }
    g[first(q)+l]+=bias;
    g[L+i]+=leak;
    if(q>=A){
        g[W+64*(q-A)+l]+=g0;g[W+64*(q-A)+32+l]+=g1;
    }else if(q<F)g[R+i]+=g0;
}

// Forward eligibility recurrence for each trainable synapse. Different
// columns of a tied tile have different postsynaptic resets and hence traces.
__global__ void traces(Job j){
    int a=blockIdx.x*blockDim.x+threadIdx.x,r=a/(B+C),p=a%(B+C);
    if(r>=j.batch)return;
    float *g=j.g+size_t(r)*NP;
    if(p<B){
        int m=p/256,row=(p%256)/16,k=p%16,src=4*region_snn::next_tile<1>(m);
        float total=0;
        #pragma unroll 1
        for(int c=0;c<8;++c){
            int q=4*m+2*(row/8)+(c&1),l=4*(row&7)+c/2,i=q*32+l;
            float th=f16(j.w[U+i]),leak=f16(j.w[L+i]),e=0.f;
            for(int t=0;t<j.ticks;++t){
                float v=__half2float(j.v[at(j,r,t)*C+i]);
                float s=spike(j,r,t-1,src+2*(k/8)+(k&1),4*c+(k&7)/2);
                e=fmaf(leak,e,s);
                total=fmaf(e,signal(j,r,t,i)*phi(v,th),total);
                if(v>=th)e=0;
            }
        }
        g[p]=total;return;
    }
    int i=p-B,q=i/32,l=i%32;
    float th=f16(j.w[U+i]),leak=f16(j.w[L+i]);
    float be=0,le=0,pre=0,a0=0,a1=0,bg=0,lg=0,hg=0,d0=0,d1=0;
    for(int t=0;t<j.ticks;++t){
        float x=__half2float(j.v[at(j,r,t)*C+i]);
        float d=signal(j,r,t,i)*phi(x,th);
        be=fmaf(leak,be,1.f);le=fmaf(leak,le,pre);
        bg=fmaf(d,be,bg);lg=fmaf(d,le,lg);hg-=d;
        if(q>=A){
            a0=fmaf(leak,a0,spike(j,r,t-1,q-A,l));
            a1=fmaf(leak,a1,spike(j,r,t-1,q-A+4,l));
        }else if(q<F)a0=fmaf(leak,a0,spike(j,r,t-1,A+q,l));
        d0=fmaf(d,a0,d0);d1=fmaf(d,a1,d1);
        if(x>=th){pre=be=le=a0=a1=0;}else pre=x;
    }
    g[first(q)+l]=bg;g[L+i]=lg;g[U+i]=hg;
    if(q>=A){
        g[W+(q-A)*64+l]=d0;g[W+(q-A)*64+l+32]=d1;
    }else if(q<F)g[R+i]=d0;
}

__global__ void read_features(Job j,float *out){
    size_t a=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(a>=size_t(j.batch)*(j.terminal?1:j.ticks)*C)return;
    int q=int(a%C)/32,l=lane();
    if(j.terminal){
        int r=int(a/C),n=0;
        for(int t=0;t<j.ticks;++t)n+=(j.z[at(j,r,t)*N+q]>>l)&1u;
        out[a]=n*rsqrtf(float(j.ticks));
    }else out[a]=float((j.z[(a/C)*N+q]>>l)&1u);
}

using KPtr=const void*;
KPtr entry(int k){
    switch(k){
    case 0:return (KPtr)run<false,false>;
    case 1:return (KPtr)run<false,true>;
    case 2:return (KPtr)run<true,false>;
    case 3:return (KPtr)reverse<false>;
    case 4:return (KPtr)reverse<true>;
    case 5:return (KPtr)tensor_grad;
    case 6:return (KPtr)axial_grad;
    case 7:return (KPtr)traces;
    default:return (KPtr)read_features;
    }
}
int shape(int k,int n,int *a){
    cudaFuncAttributes f{};
    auto fn=entry(k);
    auto ret=cudaFuncGetAttributes(&f,fn);
    if(ret)return ret;
    int best=0,width=0;
    for(int b=32;b<=f.maxThreadsPerBlock;b+=32){
        int blocks=0;
        ret=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,fn,b,0);
        if(ret)return ret;
        if(blocks*b>best || (blocks*b==best && b<=n && (n+b-1)/b*b-n<=(n+width-1)/std::max(1,width)*width-n)){
            width=b;best=blocks*b;
        }
    }
    if(!best)return int(cudaErrorInvalidConfiguration);
    int v[]={width,best/32,f.numRegs,int(f.localSizeBytes),int(f.sharedSizeBytes)};
    std::copy_n(v,5,a);
    return 0;
}
} // namespace one
using namespace one;
#define TRY(x) do{auto code=(x);if(code)return int(code);}while(0)
extern "C" int info3(int k,int n,int *p){return shape(k,n,p);}
extern "C" int seed3(unsigned seed,float *p){
    // First one-region warp in the public desktop geometry. All its original
    // incoming contacts remap inside that single ROI, preserving multiplicity.
    const auto graph=region_graph::build_matched();
    int index=0;
    while(index<region_snn::warps && graph.warp_roi_start[index+1]-graph.warp_roi_start[index]!=1)++index;
    if(index==region_snn::warps)return 1;
    auto v=hybrid_add_weights(M,F,2,1,seed+index);
    std::copy_n(v.data(),L,p);
    std::fill_n(p+L,C,float(FAST_LIF_LEAK));std::fill_n(p+U,C,1.f);
    p[NP]=float(graph.neighbors[graph.warp_roi_start[index]].size())*region_snn::scale;
    p[NP+1]=float(index);return 0;
}
extern "C" int forward3(Job* src,float* out,int* blocks,cudaStream_t st){
    Job j=*src;
#if ADAPTIVE_CURRENT
#if CELL_STUDY
    if((j.banks!=1 && j.banks!=4 && j.banks!=N) || (!j.mix && j.banks>1) || (j.world && j.mode!=FROZEN))
        return int(cudaErrorInvalidValue);
    if(!j.adapt || (j.mode!=FROZEN && j.mode!=FULL) || (j.mode==FULL && !j.trace))
#else
    if(!j.adapt || j.world || (j.mode!=FROZEN && j.mode!=FULL) || (j.mode==FULL && !j.trace))
#endif
        return int(cudaErrorNotSupported);
#endif
    int b=blocks[j.world?2:0],grid=(j.batch*32+b-1)/b;
    if(j.world)run<true,false><<<grid,b,0,st>>>(j,0,j.ticks);
    else run<false,false><<<grid,b,0,st>>>(j,0,j.ticks);
    TRY(cudaGetLastError());
    if(out){
        b=blocks[8];
        size_t n=size_t(j.batch)*(j.terminal?1:j.ticks)*C;
        read_features<<<(n+b-1)/b,b,0,st>>>(j,out);
    }
    return cudaGetLastError();
}
extern "C" int backward3(Job* src,int* blocks,cudaStream_t st){
    Job j=*src;
#if ADAPTIVE_CURRENT
    if(j.mode!=FULL || !j.trace || !j.dcurrent || !j.dadapt)return int(cudaErrorNotSupported);
#endif
    if(j.mode==EPROP || j.mode==LOCAL){
        if(j.ring || j.gain)return int(cudaErrorNotSupported);
        int b=blocks[7];
        traces<<<(j.batch*(B+C)+b-1)/b,b,0,st>>>(j);
        TRY(cudaGetLastError());
    }
    for(int hi=j.ticks;hi>0;){
        int lo=((hi-1)/j.seg)*j.seg;
        if(j.mode==REPLAY){
            int b=blocks[1];
            run<false,true><<<(j.batch*32+b-1)/b,b,0,st>>>(j,lo,hi);
            TRY(cudaGetLastError());
        }
        if(j.mode==EPROP || j.mode==LOCAL){
            int b=blocks[4];
            reverse<true><<<(j.batch*32+b-1)/b,b,0,st>>>(j,lo,hi);
        }else{
            int b=blocks[3];
            reverse<false><<<(j.batch*32+b-1)/b,b,0,st>>>(j,lo,hi);
            TRY(cudaGetLastError());
            if(j.mode!=INPUT){
                b=blocks[5];
                tensor_grad<<<(j.batch*M*32+b-1)/b,b,0,st>>>(j,lo,hi);
                TRY(cudaGetLastError());
                b=blocks[6];
                axial_grad<<<(j.batch*C+b-1)/b,b,0,st>>>(j,lo,hi);
            }
        }
        TRY(cudaGetLastError());
        hi=lo;
    }
    return 0;
}
