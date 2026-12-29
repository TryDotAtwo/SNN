// Matrix row = postsynaptic lane, column = presynaptic lane.
// Each warp owns two 24-group banks and one 12-group bank.
__device__ __forceinline__ float credit21(const half* later,const float* w,int idx){
    int base=idx/cells_per_warp*slab_stride + (idx%cells_per_warp/768)*1024;
    int j=idx&31;
    float g=0.f, v=__half2float(later[idx]);
    #pragma unroll
    for(int b=0;b<32;b++)
        g=fmaf(__shfl_sync(0xffffffffu,v,b),w[base+32*b+j],g);
    return g;
}
__global__ void grad21(const half* raw,const half* delta,float* grad,int ticks,float inv,Thresholds th){
    int warp=blockIdx.x/3,f=blockIdx.x%3;
    int lane=threadIdx.x%32,j=threadIdx.x/32;
    float g[4]={};
    int base=warp*cells_per_warp+f*768;
    for(int r=0;r<(f==2?12:24);r++){
        int idx=base+32*r+lane;
        float theta=threshold_float(th,threshold_module(idx));
        for(int t=1;t<ticks;t++){
            unsigned mask=__ballot_sync(0xffffffffu,__half2float(raw[(t-1)*neurons+idx])>=theta);
            float v=__half2float(delta[t*neurons+idx]);
            #pragma unroll
            for(int k=0;k<4;k++)g[k]+=((mask>>(8*k+j))&1)?v:0.f;
        }
    }
    for(int k=0;k<4;k++)grad[warp*slab_stride+1024*f+32*(8*k+j)+lane]+=g[k]*inv;
}
