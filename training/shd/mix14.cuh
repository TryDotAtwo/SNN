// Direct regions use the learned write. All other regions contribute a time mean.
__global__ void mix14(const float* x,const float* a,float* z,float* d){
    int r=blockIdx.x*blockDim.x+threadIdx.x;
    if(r>=R8)return;
    int b=(r*C8+R8-1)/R8;
    float v=0.f;
    if(b<C8 && b*R8/C8==r){
        for(int t=0;t<T8;t++){
            int i=t*C8+b;
            float diff=x[t*R8+r]-v;
            if(d)d[i]=diff;
            v=fmaf(a[i],diff,v);
        }
    }else{
        for(int t=0;t<T8;t++)v=fmaf(1.f/T8,x[t*R8+r],v);
    }
    z[r]=v;
}
__global__ void grad14(const float* z,const float* err,float* grad){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<R8*classes)grad[i]+=err[i/R8]*z[i%R8];
    if(i<classes)grad[readout_width*classes+i]+=err[i];
}
__global__ void back14(const float* w,const float* err,const float* a,float* d,float* result,const shape::Region* reg){
    int r=blockIdx.x*blockDim.x+threadIdx.x;
    if(r>=R8)return;
    int b=(r*C8+R8-1)/R8;
    bool direct=b<C8&&b*R8/C8==r;
    float g=0.f,gain=readout_gain/(2.f*reg[r].cells);
    for(int c=0;c<classes;c++)g=fmaf(w[c*R8+r],err[c],g);
    for(int t=T8-1;t>=0;t--){
        int i=t*C8+b;
        float alpha=direct?a[i]:1.f/T8;
        if(direct)d[i]*=g*alpha*(1.f-alpha);
        result[2*t*R8+r]=result[(2*t+1)*R8+r]=gain*g*alpha;
        if(direct)g*=1.f-alpha;
    }
}
static_assert(R8*classes<=G8);
