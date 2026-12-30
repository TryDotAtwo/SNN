// SPDX-License-Identifier: Apache-2.0
#include "native.cuh"
namespace population { int launch(ensemble::Job&,int,int,cudaStream_t); }
extern "C" int head_call(ensemble::Job*,int,int,cudaStream_t);

namespace ensemble {
struct Read {
    const float* coeff;  // raw features, final row bias
    float* scratch;      // bipolar output IF residual and spike traces
    const float* stats;  // IF center and gain
    int kind;            // 0 linear, 1 polynomial, 2 output IF, 3 hidden, 4 vote
    int groups;
    const float* infer_syn;
};
struct World {
    const float* project; // affine current map [D+1,32], or alphabet table
    const double* law;    // center & radius, or A,B,P,limit
    float* state;
    int kind;             // 1 forecast, 2 control, 3 next symbol
    int dims;
};

__device__ inline float reduce(float x){
    #pragma unroll
    for(int d=16;d;d/=2) x+=__shfl_down_sync(full,x,d);
    return x;
}
// Each local decision is computed once, then tallied in the CTA.
// Choose one warp per row, using atomic shared histogram updates.
__global__ void plurality(Job j, Read m, int at){
    extern __shared__ unsigned tally[];
    int r=blockIdx.x, s=at<0 ? blockIdx.y : at, lane=threadIdx.x;
    int width=j.w/m.groups, k=j.classes;
    const size_t row=size_t(r)*j.slots+s;
    const float* x=j.message+row*j.w;
    for(int c=lane;c<k;c+=32) tally[c]=0;
    __syncwarp();
    for(int g=lane;g<m.groups;g+=32){
        int choice=0;
        float best=-INFINITY;
        for(int c=0;c<k;++c){
            float a=m.coeff[(j.w+g)*k+c];
            for(int i=g*width;i<(g+1)*width;++i)
                a=fmaf(x[i],m.coeff[i*k+c],a);
            if(a>best){ best=a; choice=c; }
        }
        atomicAdd(tally+choice,1u);
    }
    __syncwarp();
    for(int c=lane;c<k;c+=32) j.answer[row*k+c]=float(tally[c])/m.groups;
}

__global__ void readout(Job j, Read m, int at){
    const int lane=threadIdx.x;
    const int r=blockIdx.x, c=blockIdx.y, k=j.classes;
    const float* weight=m.coeff+c;
    float v=0, trace=0;
    if(m.kind==2 && at>0){
        v=m.scratch[(2*r)*k+c]; trace=m.scratch[(2*r+1)*k+c];
    }
    for(int s=at<0?0:at;s<(at<0?j.slots:at+1);++s){
        int stride=m.kind==1?3*j.w:j.w;
        const size_t sample=size_t(r)*j.slots+s;
        auto x=j.message+sample*j.w;
        float a=0;
        if(m.kind==4){
            const int width=j.w/m.groups;
            for(int g=lane;g<m.groups;g+=32){
                float best=-INFINITY;
                int choice=0;
                for(int l=0;l<k;++l){
                    float value=m.coeff[(j.w+g)*k+l];
                    for(int d=0;d<width;++d){
                        int w=g*width+d;
                        value=fmaf(x[w],m.coeff[w*k+l],value);
                    }
                    if(value>best){choice=l;best=value;}
                }
                a+=float(choice==c);
            }
        }else{
            for(int w=lane;w<j.w;w+=32){
                float f=x[w];
                a=fmaf(f,weight[w*k],a);
                if(m.kind==1){
                    a=fmaf(f*f,weight[(j.w+w)*k],a);
                    a=fmaf(f*x[(w+1)%j.w],weight[(2*j.w+w)*k],a);
                }
            }
        }
        a=reduce(a);
        if(lane==0){
            if(m.kind==4) a/=m.groups;
            else a+=weight[stride*k];
            if(m.kind==2){
                float center=m.stats[c],gain=m.stats[k+c];
                v=fmaf(j.leak,v,(a-center)*gain);
                float spikes=truncf(v);
                v-=spikes;
                trace=fmaf(j.leak,trace,spikes);
                a=center+(1.f-j.leak)*trace/gain;
            }
            j.answer[sample*k+c]=a;
        }
    }
    if(m.kind==2 && !lane && at>=0){
        m.scratch[(2*r)*k+c]=v; m.scratch[(2*r+1)*k+c]=trace;
    }
}

__global__ void move(Job j, World p, int t){
    int r=blockIdx.x, lane=threadIdx.x;
    auto u=j.answer+(size_t(r)*j.t+t)*j.classes;
    float* next=const_cast<float*>(j.input)+(size_t(r)*j.t+t+1)*32;
    if(p.kind==3) {
        int c=0;
        for(int i=1;i<j.classes;++i) if(u[i]>u[c]) c=i;
        next[lane]=p.project[32*c+lane];
        return;
    }
    auto x=p.state+r*p.dims;
    auto law=p.law;
    if(!lane){
        if(p.kind==1){
            double norm=0, delta[3], radius=law[3];
            for(int d=0;d<3;++d){
                delta[d]=fmin(radius,fmax(-radius,double(u[d])-law[d]));
                norm+=delta[d]*delta[d];
            }
            for(int d=0;d<3;++d) x[d]=law[d]+delta[d]/fmax(1.,sqrt(norm)/radius);
        }else{
            double a=fmin(law[10],fmax(-law[10],double(u[0])));
            double m=law[0]*x[0]+law[1]*x[1]+law[4]*a;
            double v=law[2]*x[0]+law[3]*x[1]+law[5]*a;
            double e=m*(law[6]*m+law[7]*v)+v*(law[8]*m+law[9]*v);
            double scale=sqrt(fmax(1.,e));
            x[0]=m/scale; x[1]=v/scale;
        }
    }
    __syncwarp();
    float z=p.project[p.dims*32+lane];
    for(int i=0;i<p.dims;++i) z=fmaf(x[i],p.project[32*i+lane],z);
    next[lane]=tanhf(z);
}
}
#define CHECK(X) do{int rc=(X);if(rc) return rc;}while(0)
extern "C" int read_call(ensemble::Job* j,ensemble::Read* m,cudaStream_t st){
    if(m->kind==3) return head_call(j,-1,1,st);
    if(m->kind==4 && j->slots<=65535 && j->classes*4<=49152)
        ensemble::plurality<<<dim3(j->n,j->slots),32,j->classes*4,st>>>(*j,*m,-1);
    else ensemble::readout<<<dim3(j->n,j->classes),32,0,st>>>(*j,*m,-1);
    return cudaGetLastError();
}

// Only this fallback and interacting environments page out the half2 state.
// All timesteps and simulator actions are issued from compiled code.
extern "C" int pages(ensemble::Job* src,ensemble::Read* model,ensemble::World* world,cudaStream_t st){
    using namespace ensemble;
    Job j=*src;
    if(world && (j.emit!=1 || j.t!=j.slots || !model)) return cudaErrorInvalidValue;
    for(int t=0;t<j.t;++t){
        j.step=t;
        CHECK(population::launch(j,1,j.n,st));
        if(j.loop && ((t+1)%j.interval==0 || t==j.t)){
            int s=t/j.emit;
            Job controller=j;
            // The command network takes its first step after one interval.
            // Its bank has been zeroed in the caller.
            controller.hidden=nullptr;
            CHECK(head_call(&controller,s,0,st));
        }
        if(!world) continue;
        if(model->kind==3){
            Job forecast=j;
            forecast.commands=nullptr;
            forecast.syn=model->infer_syn;
            forecast.audit+=j.n*32*3;
            CHECK(head_call(&forecast,t,1,st));
        }else if(model->kind==4 && j.classes*4<=49152){
            plurality<<<j.n,32,j.classes*4,st>>>(j,*model,t);
            CHECK(cudaGetLastError());
        }else{
            readout<<<dim3(j.n,j.classes),32,0,st>>>(j,*model,t);
            CHECK(cudaGetLastError());
        }
        if(t+1<j.t){
            move<<<j.n,32,0,st>>>(j,*world,t);
            CHECK(cudaGetLastError());
        }
    }
    return 0;
}
