// Gate reads internal pooled spikes exclusively. No frame or schedule access.
__global__ void encode10(const float* x,float* u){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=C8*T8)return;
    float v=x[(i/C8)*R8+(i%C8)*R8/C8];
    u[i]=fminf(1.f,fmaxf(0.f,2.f*(v-.5f)));
}
// Transpose of (-6 + 7u + 64Wu), through u=clip(2*x-1,0,1).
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
