// Reserve a zero-feature tail for calibration state in the checkpoint.
constexpr int Q12 = G8+C8*C8;
static_assert(Q12+C8 <= readout_width);
__global__ void calibrate12(const float* x,const uint8_t* frames,int row,float* q,bool separate,bool init){
    int b=threadIdx.x;
    __shared__ int full[C8],empty[C8];
    float prior=b<C8?(init?.5f:q[b]):0.f;
    if(b<C8){
        int n=0,k=0;
        for(int t=0;t<T8;t++){
            int i=(row*ticks+t*2)*C8+b;
            bool quiet=(frames[i]+frames[i+C8]==0);
            n+=quiet;
            k+=quiet && x[t*R8+b*R8/C8]>prior;
        }
        full[b]=k;empty[b]=n;
    }
    __syncthreads();
    if(b>=C8)return;
    int k=full[b],n=empty[b];
    if(!separate){
        k=n=0;
        for(int j=0;j<C8;j++){k+=full[j]; n+=empty[j];}
    }
    q[b]=n?fminf(7.5f,fmaxf(0.f,prior+.04f*(float(k)/n-.05f))):prior;
}
// Gate reads internal pooled spikes exclusively. No frame or schedule access.
__global__ void encode10(const float* x,float* u,const float* q,bool init){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=C8*T8)return;
    float v=x[(i/C8)*R8+(i%C8)*R8/C8];
    u[i]=fminf(1.f,fmaxf(0.f,2.f*(v-(init?.5f:q[i%C8]))));
}
// Transpose of (-6 + 7u + 64Wu), through u=clip(2*(x-q),0,1).
// One thread owns each aligned region and two-tick window.
__global__ void route10(const float* u,const float* w,const float* d,
                        float* result,const shape::Region* reg,int mode){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=C8*T8)return;
    int j=i%C8,t=i/C8,r=j*R8/C8;
    float g=7.f*d[i];
    if(mode!=2){
        for(int b=0;b<C8;b++) g=fmaf(64.f*w[G8+j*C8+b],d[t*C8+b],g);
    }
    float h=(u[i]>0.f && u[i]<1.f)?1.f:0.f;
    float delta=g*h*h*readout_gain/reg[r].cells;
    result[2*t*R8+r]+=delta;
    result[(2*t+1)*R8+r]+=delta;
}
