// One independent write controller per input-aligned region.
// Unused zero features in class 0 store the gate projection, column major.
constexpr int R8=shape::regions_count, C8=140, T8=50, G8=R8+C8*C8;
static_assert(G8+C8*C8 <= readout_width && ticks==100 && bands==C8);
__global__ void encode8(const uint8_t* frames,int row,float* u) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=C8*T8)return;
    int p=row*ticks*C8+(i/C8)*2*C8+i%C8;
    u[i]=fminf(1.f, (frames[p]+frames[p+C8])*(1.f/6));
}
__global__ void gate8(const float* u,const float* w,float* a,int mode){
    int b=threadIdx.x, t=blockIdx.x;
    __shared__ float s[C8];
    if(b<C8)s[b]=u[t*C8+b];
    __syncthreads();
    if(b>=C8)return;
    float q=-6.f+7.f*s[b];
    if (mode!=2) {
        #pragma unroll 4
        for(int j=0;j<C8;j++)q=fmaf(64.f*w[G8+j*C8+b],s[j],q);
    }
    a[t*C8+b]=1.f/(1.f+__expf(-q));
}
__global__ void trace8(const float* x,const float* u,const float* a,float* z,float* d,int mode){
    int r=blockIdx.x*blockDim.x+threadIdx.x;
    if(r>=R8)return;
    int b=(r*C8+R8-1)/R8;
    bool direct=b<C8 && b*R8/C8==r;
    float v=0.f;
    for(int t=0;t<T8;t++){
        float alpha=direct?a[t*C8+b]:.06f;
        float value=mode==1 ? (direct?u[t*C8+b]:0.f) : x[t*R8+r];
        if(d && direct)d[t*C8+b]=value-v;
        v=fmaf(alpha,value-v,v);
    }
    z[r]=v;
}
__global__ void back8(const float* a,float* d,const float* dz,float* result,const shape::Region* reg,int mode){
    int r=blockIdx.x*blockDim.x+threadIdx.x;
    if(r>=R8)return;
    int b=(r*C8+R8-1)/R8;
    bool direct=b<C8 && b*R8/C8==r;
    float g=dz[r],gain=mode==1?0.f:readout_gain/(2.f*reg[r].cells);
    for(int t=T8-1;t>=0;t--){
        int i=t*C8+b;
        float alpha=direct?a[i]:.06f;
        if(direct)d[i]*=g*alpha*(1.f-alpha);
        result[2*t*R8+r]=result[(2*t+1)*R8+r]=gain*g*alpha;
        g*=1.f-alpha;
    }
}
__global__ void weight8(const float* u,const float* d,float* grad) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=C8*C8)return;
    float g=0.f;
    for(int t=0;t<T8;t++)g=fmaf(u[t*C8+i/C8],d[t*C8+i%C8],g);
    grad[G8+i]+=64.f*g;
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

