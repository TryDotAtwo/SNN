// SPDX-License-Identifier: Apache-2.0
// Log-domain CTC. Each block owns one sequence, one thread per active
// state when possible. Longer transcriptions use strided state loops.
__device__ __forceinline__ float plus_log(float a,float b){
    float h=fmaxf(a,b);
    return isinf(h)?h:h+log1pf(expf(-fabsf(a-b)));
}
extern "C" __global__ void ctc(
    const float *__restrict__ lp, const int *__restrict__ labels,
    const int *__restrict__ shape, const int *__restrict__ owner,
    const int *__restrict__ rows, int ticks,int classes,int stride,int anchor,
    float *__restrict__ history, float *__restrict__ tmp,
    float *__restrict__ err, float *__restrict__ loss){
    int r=blockIdx.x,i=rows[r],lane=threadIdx.x;
    int T=shape[2*i],S=shape[2*i+1];
    const int *y=labels+(long long)i*stride;
    float *a=history+(long long)r*ticks*stride;
    float *b=tmp+(long long)r*2*stride;
    const float *p=lp+(long long)r*ticks*classes;
    float *g=err+(long long)r*ticks*classes;
    const float none=-1.f/0.f;
    // Odd states emit one label. Even states emit the blank symbol.
    for(int t=0;t<T;t++){
        int allowed=anchor?owner[(long long)i*ticks+t]:0;
        for(int s=lane;s<S;s+=blockDim.x){
            float z=(s<2)?0.f:none;
            if(t){
                const float *prev=a+(long long)(t-1)*stride;
                z=prev[s];
                if(s>0)z=plus_log(z,prev[s-1]);
                if(s>=2 && (s&1) && y[s]!=y[s-2])z=plus_log(z,prev[s-2]);
            }
            a[(long long)t*stride+s]=(anchor && (s&1) && allowed!=s)?none:
                                           z+p[(long long)t*classes+y[s]];
        }
        __syncthreads();
    }
    const float *last=a+(long long)(T-1)*stride;
    float total=S>1?plus_log(last[S-1],last[S-2]):last[0];
    if(!lane)loss[r]=-total;
    for(int t=T-1;t>=0;t--){
        float *out=b+(t&1)*stride;
        const float *next=b+((t+1)&1)*stride;
        const float *v=p+(long long)(t+1)*classes;
        int allowed=(anchor && t+1<T)?owner[(long long)i*ticks+t+1]:0;
        for(int s=lane;s<S;s+=blockDim.x){
            float h=(s+2>=S)?0.f:none;
            if(t+1<T){
                h=(anchor && (s&1) && allowed!=s)?none:next[s]+v[y[s]];
                if(s+1<S && (!anchor || (s&1) || allowed==s+1))
                    h=plus_log(h,next[s+1]+v[y[s+1]]);
                if(s+2<S && (s&1) && y[s]!=y[s+2] && (!anchor || allowed==s+2))
                    h=plus_log(h,next[s+2]+v[y[s+2]]);
            }
            out[s]=h;
        }
        __syncthreads();
        for(int k=lane;k<classes;k+=blockDim.x){
            float posterior=0.f;
            for(int s=(k==y[0]?0:1);s<S;s+=2)
                if(y[s]==k)posterior+=expf(a[(long long)t*stride+s]+out[s]-total);
            long long ix=(long long)t*classes+k;
            g[ix]=expf(p[ix])-posterior;
        }
        __syncthreads();
    }
}
