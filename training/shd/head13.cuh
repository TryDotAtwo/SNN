// Frozen head replay only.
__global__ void mean13(const float* x,float* z){
    int j=blockDim.x*blockIdx.x+threadIdx.x;
    if(j<998){
        float v=0;
        for(int t=0;t<50;t++)v=fmaf(.02f,x[t*998+j],v);
        z[j]=v;
    }
}
__global__ void mix13(const float* x,float* z){
    int j=blockDim.x*blockIdx.x+threadIdx.x;
    if(j>=998||((j*140+997)/998)*998/140==j)return;
    float v=0;
    for(int t=0;t<50;t++)v=fmaf(.02f,x[t*998+j],v);
    z[j]=v;
}
