// SPDX-License-Identifier: Apache-2.0
// Independent CUDA implementation of the LIF/adLIF dynamics in Bittar & Garner
// (2022), DOI 10.3389/fnins.2022.865897. Zero initial states throughout.
// Feedforward cells scan one record per thread. Recurrent cells share one
// vector of binary presynaptic events inside a CTA for each record.
template<bool Rec, bool Adapt>
__global__ void unroll(const float* x,const float* par,const float* recurrent,
                       float* us,float* ws,float* zs,int B,int T,int H,int record
#ifdef CONTINUE_UPPER
                       ,float *state,int resume
#endif
                       ){
    extern __shared__ float prev[];
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int b=Rec?blockIdx.x:i/H;
    int h=Rec?threadIdx.x:i%H;
    if(!Rec && b>=B)return;
    bool valid=h<H;
    float alpha=valid?par[h]:0.f, beta=(Adapt && valid)?par[H+h]:0.f;
    float a=(Adapt && valid)?par[2*H+h]:0.f, q=(Adapt && valid)?par[3*H+h]:0.f;
    float u=0.f,w=0.f,s=0.f,count=0.f;
#ifdef CONTINUE_UPPER
    long long base=(long long)b*4*H+h;
    if(valid && resume){
        u=state[base];w=state[base+H];s=state[base+2*H];count=state[base+3*H];
    }
#endif
    for(int t=0;t<T;++t){
        if(Rec){
            if(t)__syncthreads();
            if(valid)prev[h]=s;
            __syncthreads();
        }
        if(valid){
            long long idx=((long long)b*T+t)*H+h;
            float current=x[idx];
            if(Rec){
                float syn=0.f;
                #pragma unroll 4
                for(int j=0;j<H;++j)syn=fmaf(prev[j],recurrent[j*H+h],syn);
                current+=syn;
            }
            if(Adapt)w=beta*w+a*u+q*s;
            u=alpha*(u-s)+(1.f-alpha)*(current-w);
            s=(u>1.f);
            if(record>0){
                us[idx]=u;
                if(Adapt)ws[idx]=w;
            }
            if(record<0)count+=s;
            else zs[idx]=s;
        }
    }
#ifdef CONTINUE_UPPER
    if(valid){
        state[base]=u;state[base+H]=w;state[base+2*H]=s;state[base+3*H]=count;
    }
#endif
    if(valid && record<0)zs[b*H+h]=count*rsqrtf(float(T));
}

template<bool Rec,bool Adapt>
__global__ void adjoint(const float* us,const float* ws,const float* zs,const float* par,
                        const float* recurrent_t,const float* upstream,float* dx,float* dpar,
                        int B,int T,int H,int terminal){
    extern __shared__ float d[];
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int b=Rec?blockIdx.x:i/H;
    int h=Rec?threadIdx.x:i%H;
    if(!Rec && b>=B)return;
    bool valid=h<H;
    float alpha=valid?par[h]:0.f, beta=(Adapt && valid)?par[H+h]:0.f;
    float a=(Adapt && valid)?par[2*H+h]:0.f, q=(Adapt && valid)?par[3*H+h]:0.f;
    float du=0,dw=0,ds=0,da=0,db=0,dc=0,dq=0;
    for(int t=T-1;t>=0;--t){
        if(Rec && t<T-1)__syncthreads();
        if(valid){
            long long idx=((long long)b*T+t)*H+h;
            float up=t?us[idx-H]:0.f,sp=t?zs[idx-H]:0.f,wp=(Adapt && t)?ws[idx-H]:0.f;
            float u=us[idx],g=upstream[terminal?b*H+h:idx]+ds;
            // Boxcar derivative of 1[u>1] and the subtractive reset.
            du+=(u>.5f && u<=1.5f)?g:0.f;
            da=fmaf(du,(up-sp-u)/(1.f-alpha),da);
            float drive=du*(1.f-alpha);
            dx[idx]=drive;
            if(Rec)d[h]=drive;
            if(Adapt){
                dw-=drive;
                db=fmaf(dw,wp,db);dc=fmaf(dw,up,dc);dq=fmaf(dw,sp,dq);
            }
            ds=-alpha*du+q*dw;
            du=alpha*du+a*dw;
            dw*=beta;
        }
        if(Rec){
            __syncthreads();
            if(valid){
                float x=0.f;
                #pragma unroll 4
                for(int j=0;j<H;++j)x=fmaf(d[j],recurrent_t[j*H+h],x);
                ds+=x;
            }
        }
    }
    if(valid){
        dpar[(b*4)*H+h]=da;
        if(Adapt){
            dpar[(b*4+1)*H+h]=db;
            dpar[(b*4+2)*H+h]=dc;
            dpar[(b*4+3)*H+h]=dq;
        }
    }
}

// The next observation is generated on device; there is no access to the
// reference history beyond the first observation. Also used for generation.
template<bool Rec,bool Adapt>
__global__ void interact(const float* first,const float* input,const float* par,
                         const float* recurrent,const float* head,const double* law,
                         float* answer,int T,int D,int H,int K,int world){
    extern __shared__ float buf[];
    float *u=buf,*w=u+H,*s=w+H,*next=s+H,*ys=next+H;
    __shared__ float state[3];
    __shared__ int token;
    int b=blockIdx.x,i=threadIdx.x,l=i%32;
    for(int h=i;h<H;h+=blockDim.x)u[h]=w[h]=s[h]=0.f;
    if(world!=3 && i<D)state[i]=first[b*D+i];
    if(world==3 && !i){
        int a=0;
        for(int d=1;d<D;d++)if(first[b*D+d]>first[b*D+a])a=d;
        token=a;
    }
    for(int t=0;t<T;t++){
        __syncthreads();
        for(int h=i;h<H;h+=blockDim.x){
            float a=par[h],current=input[D*H+h];
            if(world==3)current+=input[token*H+h];
            else for(int d=0;d<D;d++)current=fmaf(state[d],input[d*H+h],current);
            if(Rec){
                float syn=0.f;
                #pragma unroll 4
                for(int j=0;j<H;++j)syn=fmaf(s[j],recurrent[j*H+h],syn);
                current+=syn;
            }
            if(Adapt)w[h]=par[H+h]*w[h]+par[2*H+h]*u[h]+par[3*H+h]*s[h];
            u[h]=a*(u[h]-s[h])+(1-a)*(current-w[h]);
            next[h]=u[h]>1.f;
        }
        __syncthreads();
        for(int k=i/32;k<K;k+=blockDim.x/32){
            float sum=0.f;
            const float *col=head+k*(H+1);
            for(int h=l;h<H;h+=32)sum=fmaf(next[h],col[h],sum);
            #pragma unroll
            for(int d=16;d;d>>=1)sum+=__shfl_xor_sync(0xffffffffu,sum,d);
            if(!l){
                float y=sum+col[H]+(world==1?state[k]:0.f);
                ys[k]=y;
                answer[((long long)b*T+t)*K+k]=y;
            }
        }
        __syncthreads();
        if(!i){
            if(world==1){
                double d[3],norm=0,rad=law[3];
                for(int k=0;k<3;++k){d[k]=fmin(rad,fmax(-rad,double(ys[k])-law[k]));norm+=d[k]*d[k];}
                for(int k=0;k<3;++k)state[k]=float(law[k]+d[k]/fmax(1.,sqrt(norm)/rad));
            }else if(world==2){
                double y=fmin(law[10],fmax(-law[10],double(ys[0])));
                double m=law[0]*state[0]+law[1]*state[1]+law[4]*y;
                double v=law[2]*state[0]+law[3]*state[1]+law[5]*y;
                double sc=sqrt(fmax(1.,m*(law[6]*m+law[7]*v)+v*(law[8]*m+law[9]*v)));
                state[0]=float(m/sc);state[1]=float(v/sc);
            }else{
                int best=0;
                for(int k=1;k<K;++k)if(ys[k]>ys[best])best=k;
                token=best;
            }
        }
        auto swap=s;s=next;next=swap;
    }
}
