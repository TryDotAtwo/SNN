#pragma once
// Included inside path25, SHD_CUBE_TRAIN only. A root supplies the only
// observed colours. Thereafter a turn selects a shared 48 x 48 synapse bank.
namespace event_fit {
constexpr int batch=32, sites=48, colors=6, channels=sites*colors, moves=18;
constexpr int rows=moves*sites, params=rows*sites;
static_assert(steps==8 && ticks==25 && threads%32==0);
constexpr unsigned all=0xffffffffu;

__device__ __forceinline__ int command(const uint8_t* boards,int t) {
    const int a=boards[t*sites]+6*int(boards[t*sites+1]);
    if(a>=moves) asm volatile("trap;");
    return a;
}

// One warp per row, the first 16 lanes hold a second source.
__global__ void normalize(const float* logits,float* weights) {
    const int lane=threadIdx.x%32;
    const int row=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(row>=rows) return;
    const int j=row*sites+lane;
    const float x=logits[j], y=lane<16 ? logits[j+32] : -3.402823466e38f;
    float peak=fmaxf(x,y);
    #pragma unroll
    for(int d=16;d;d>>=1) peak=fmaxf(peak,__shfl_xor_sync(all,peak,d));
    const float a=expf(x-peak), b=lane<16 ? expf(y-peak) : 0.f;
    float sum=a+b;
    #pragma unroll
    for(int d=16;d;d>>=1) sum+=__shfl_xor_sync(all,sum,d);
    weights[j]=a/sum;
    if(lane<16) weights[j+32]=b/sum;
}

// One CTA per eight-board walk, one lane per (destination,colour).
// Every extra start within a walk replaces the complete previous state.
__global__ void rollout(const uint8_t* boards,unsigned starts,const float* weights,
                        float* spikes,float* potential) {
    __shared__ float state[2][channels];
    const int i=threadIdx.x, dst=i/colors, c=i%colors;
    const int first=blockIdx.x*steps;
    #pragma unroll 1
    for(int t=first;t<first+steps;++t) {
        float u=0.f;
        if(starts & (1u<<t)) {
            u=float(boards[t*sites+dst]==c);
        } else {
            const float* w=weights+(command(boards,t)*sites+dst)*sites;
            const float* prev=state[(t&1)^1];
            #pragma unroll 4
            for(int p=0;p<sites;++p) u=fmaf(w[p],prev[p*colors+c],u);
        }
        potential[t*channels+i]=u;
        state[t&1][i]=spikes[t*channels+i]=float(u>=0.5f);
        __syncthreads();
    }
}

// The order of additions matches the input bank's sticker-major layout.
// A silent destination contributes nothing; no fallback colour is invented.
__global__ void project(const float* spikes,const float* input,half* external) {
    constexpr int words=channels/32;
    __shared__ unsigned bits[words];
    const int b=blockIdx.y, lane=threadIdx.x;
    if(lane<32) {
        #pragma unroll
        for(int j=0;j<words;++j) {
            const unsigned mask=__ballot_sync(all,spikes[b*channels+32*j+lane]!=0.f);
            if(!lane) bits[j]=mask;
        }
    }
    __syncthreads();
    const int r=blockIdx.x*blockDim.x+lane;
    if(r>=n) return;
    float x=input[channels*n+r];
    for(int j=0;j<words;++j)
        for(unsigned mask=bits[j];mask;mask&=mask-1)
            x+=input[(32*j+__ffs(mask)-1)*n+r];
    const half h=__float2half_rn(x);
    #pragma unroll
    for(int t=0;t<ticks;++t)
        external[(b*ticks+t)*n+r]=t%10==0 ? h : __float2half_rn(0.f);
}

// Direct dL/ds from the SNN, excluding the bias column. The drive
// adjoint already combines the three pulses and is in unscaled FP32.
__global__ void input_transpose(const float* input,const float* drive_grad,float* delta) {
    const int i=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x%32;
    if(i>=batch*channels) return;
    float g=0.f;
    for(int r=lane;r<n;r+=32)
        g=fmaf(input[(i%channels)*n+r],drive_grad[(i/channels)*n+r],g);
    #pragma unroll
    for(int d=16;d;d>>=1) g+=__shfl_down_sync(all,g,d);
    if(!lane) delta[i]=g;
}

// In place: dL/ds -> dL/du. Colours are independent until weight reduction.
// The broad surrogate keeps a derivative even if no channel crossed 0.5.
__global__ void reverse(const uint8_t* boards,unsigned starts,const float* weights,
                        const float* potential,float* delta) {
    __shared__ float adj[2][sites];
    const int p=threadIdx.x, c=blockIdx.x, first=blockIdx.y*steps;
    #pragma unroll 1
    for(int t=first+steps-1;t>=first;--t) {
        const int i=t*channels+p*colors+c;
        float du=0.f;
        if(!(starts & (1u<<t))) {
            float g=delta[i];
            if(t+1<first+steps && !(starts & (1u<<(t+1)))) {
                const float* w=weights+command(boards,t+1)*sites*sites+p;
                const float* next=adj[(t&1)^1];
                #pragma unroll 4
                for(int dst=0;dst<sites;++dst) g=fmaf(w[dst*sites],next[dst],g);
            }
            const float z=2.f*(potential[i]-0.5f);
            du=g/(1.f+z*z);
        }
        adj[t&1][p]=delta[i]=du;
        __syncthreads();
    }
}

// dU_dst,c/dlogit_dst,src = W_dst,src * (s_prev,src,c - U_dst,c).
// One writer per logit. The assignment also zeroes all unused commands.
__global__ void logits_grad(const uint8_t* boards,unsigned starts,const float* weights,
                            const float* spikes,const float* potential,const float* delta,float* grad) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=params) return;
    const int src=i%sites, dst=i/sites%sites, action=i/(sites*sites);
    float g=0.f;
    for(int t=1;t<batch;++t) {
        if((starts & (1u<<t)) || command(boards,t)!=action) continue;
        const int out=t*channels+dst*colors, in=(t-1)*channels+src*colors;
        #pragma unroll
        for(int c=0;c<colors;++c) g=fmaf(delta[out+c],spikes[in+c]-potential[out+c],g);
    }
    grad[i]=weights[i]*g;
}

// Auxiliary observation loss, one warp per (command,destination).
// For M = sum_j w_j [src_j == target], d(-log M)/dlogit_j
// is w_j minus the conditional probability of that source given the target.
// Only the training loss sees these colours. The forward rollout is unchanged.
__global__ void local_grad(const uint8_t* labels,const uint8_t* boards,unsigned starts,
                          const float* w,float* grad,float scale) {
    const int row=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x%32;
    if(row>=rows) return;
    const int action=row/sites, dst=row%sites, j=row*sites+lane;
    const float p=w[j], q=lane<16 ? w[j+32] : 0.f;
    float dp=0.f,dq=0.f;
    for(int t=1;t<batch;++t) {
        if((starts & (1u<<t)) || command(boards,t)!=action) continue;
        const uint8_t* src=labels+(t-1)*sites;
        const uint8_t target=labels[t*sites+dst];
        const float a=src[lane]==target ? p : 0.f;
        const float b=lane<16 && src[lane+32]==target ? q : 0.f;
        float mass=a+b;
        #pragma unroll
        for(int d=16;d;d>>=1) mass+=__shfl_xor_sync(all,mass,d);
        if(mass>0.f) {
            dp+=p-a/mass;
            dq+=q-b/mass;
        }
    }
    grad[j]=fmaf(scale,dp,grad[j]);
    if(lane<16) grad[j+32]=fmaf(scale,dq,grad[j+32]);
}

__global__ void update(cube_train_io::Adam adam,const float* grad) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<params) adam.apply(i,grad[i]);
}
} // namespace event_fit

inline void event_normalize(const float* logits,float* weights) {
    event_fit::normalize<<<grid(event_fit::rows*32),threads>>>(logits,weights);
    CUDA_CHECK(cudaGetLastError());
}

inline void event_rollout(const uint8_t* boards,unsigned starts,const float* logits,float* weights,
                          float* spikes,float* potential) {
    if((starts&0x01010101u)!=0x01010101u) throw std::invalid_argument("missing event walk start");
    event_normalize(logits,weights);
    event_fit::rollout<<<event_fit::batch/steps,event_fit::channels>>>(boards,starts,weights,spikes,potential);
    CUDA_CHECK(cudaGetLastError());
}

inline void event_drive(const float* spikes,const float* input_weights,half* external,int length) {
    // Each grid row projects the corresponding 288 spikes into its own 25-tick window.
    static_assert(event_fit::channels==cube_train_io::events && ticks==cube_train_io::pulse_ticks);
    event_fit::project<<<dim3(grid(n),length),threads>>>(spikes,input_weights,external);
    CUDA_CHECK(cudaGetLastError());
}

inline void event_adjoint(const uint8_t* boards,unsigned starts,const float* weights,
                          const float* spikes,const float* potential,const float* input_weights,
                          const float* drive_grad,float* grad) {
    // Stream-ordered scratch for 32 x 288 adjoints. No device synchronisation.
    float* delta=nullptr;
    CUDA_CHECK(cudaMallocAsync(reinterpret_cast<void**>(&delta),
                               event_fit::batch*event_fit::channels*sizeof(float),0));
    event_fit::input_transpose<<<grid(event_fit::batch*event_fit::channels*32),threads>>>(
        input_weights,drive_grad,delta);
    event_fit::reverse<<<dim3(event_fit::colors,event_fit::batch/steps),event_fit::sites>>>(
        boards,starts,weights,potential,delta);
    event_fit::logits_grad<<<grid(event_fit::params),threads>>>(
        boards,starts,weights,spikes,potential,delta,grad);
    CUDA_CHECK(cudaFreeAsync(delta,0));
    CUDA_CHECK(cudaGetLastError());
}

inline void event_local(const uint8_t* labels,const uint8_t* boards,unsigned starts,
                        const float* w,float* grad,float scale) {
    event_fit::local_grad<<<grid(event_fit::rows*32),threads>>>(labels,boards,starts,w,grad,scale);
    CUDA_CHECK(cudaGetLastError());
}

inline void event_step(float* logits,float* m,float* v,const float* grad,unsigned step) {
    if(!step) throw std::invalid_argument("event Adam step is one-based");
    static const float lr=[] {
        const char* text=std::getenv("CUBE_EVENT_LR");
        if(!text) return 0.05f;
        char* end=nullptr;
        const float rate=std::strtof(text,&end);
        if(*end || !(rate>0.f) || !std::isfinite(rate))
            throw std::invalid_argument("CUBE_EVENT_LR expects a finite positive rate");
        return rate;
    }();
    const cube_train_io::Adam adam{logits,m,v,lr/(1.f-std::pow(0.9f,float(step))),
                                  1.f/(1.f-std::pow(0.999f,float(step)))};
    event_fit::update<<<grid(event_fit::params),threads>>>(adam,grad);
    CUDA_CHECK(cudaGetLastError());
}
