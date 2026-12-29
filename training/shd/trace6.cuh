// Terminal memory per region. The classifier receives only terminal states
// and products of terminal states. Bins are replayed for BPTT only.
__device__ inline float update6(float v,float x,float& dv,float& dx) {
#if RECALL6 == 2
    float a = fminf(1.f,fmaxf(0.f, 2.f*x-.125f));
    dx = a + (a>0.f && a<1.f ? 2.f*(x-v) : 0.f);
#else
    float a = .06f;
    dx = a;
#endif
    dv=1.f-a;
    return fmaf(a,x-v,v);
}
__global__ void trace6(const float* x,float* z) {
    constexpr int R=shape::regions_count;
    int r=blockIdx.x*blockDim.x+threadIdx.x;
    if(r>=R)return;
    float v=0.f,dv,dx;
    for(int t=0;t<50;++t)v=update6(v,x[t*R+r],dv,dx);
    z[r]=v;
}
__global__ void project6(const float* z,float* y) {
    constexpr int R=shape::regions_count;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=readout_width)return;
    int j=i-R;
    y[i]=i<R?z[i]:(j<19600?z[(j%140)*R/140]*z[(j/140)*R/140]:0.f);
}
__global__ void adj6(const float* z,const float* w,const float* e,float* dz) {
    constexpr int R=shape::regions_count;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=R+19600)return;
    float g=0;
    for(int c=0;c<classes;c++)g=fmaf(e[c],w[c*readout_width+i],g);
    if(i<R){atomicAdd(dz+i,g);return;}
    int j=i-R,a=(j%140)*R/140,b=(j/140)*R/140;
    atomicAdd(dz+a,g*z[b]);atomicAdd(dz+b,g*z[a]);
}
__global__ void bptt6(const float* x,const float* dz,float* result,const shape::Region* reg) {
    constexpr int R=shape::regions_count;
    int r=blockIdx.x*blockDim.x+threadIdx.x;
    if(r>=R)return;
    float v=0.f,dv,dx;
    for(int t=0;t<50;t++){
        v=update6(v,x[t*R+r],dv,dx);
        result[2*t*R+r]=dv;
        result[(2*t+1)*R+r]=dx;
    }
    float g=dz[r]*readout_gain/(2.f*reg[r].cells);
    for(int t=49;t>=0;t--){
        int p=2*t*R+r;
        float back=g*result[p],out=g*result[p+R];
        result[p]=result[p+R]=out;g=back;
    }
}
