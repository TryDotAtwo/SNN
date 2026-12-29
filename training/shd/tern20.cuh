// Mode bits: 1 ternary projection, 2 binary write events.
// Full precision masters in existing G8 slots, identity STE for the projection.
__device__ __forceinline__ int tr20(float w) {return int(w>=1.f/512)-int(w<=-1.f/512);}
__global__ void pack20(const float* w,uint2* dst){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=5*C8)return;
    unsigned pos=0,neg=0;
    for(int k=0;k<32;++k){
        int j=i/C8*32+k;
        int v=j<C8?tr20(w[G8+j*C8+i%C8]):0;
        pos|=unsigned(v>0)<<k; neg|=unsigned(v<0)<<k;
    }
    dst[i]=make_uint2(pos,neg);
}
__global__ void pop20(const float* u,const uint2* masks,float* a){
    int b=threadIdx.x,t=blockIdx.x;
    __shared__ unsigned events[5];
    bool fire=b<C8 && u[t*C8+b]!=0.f;
    unsigned bits=__ballot_sync(0xffffffffu,fire);
    if(!(b&31))events[b>>5]=bits;
    __syncthreads();
    if(b>=C8)return;
    int sum=0;
    #pragma unroll
    for(int j=0;j<5;j++){
        uint2 m=masks[j*C8+b];
        sum+=__popc(events[j]&m.x)-__popc(events[j]&m.y);
    }
    a[t*C8+b]=1.f/(1.f+__expf(-(-6.f+7.f*float(fire)+0.25f*sum)));
}
