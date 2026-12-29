// One packed event per address per round. The caller supplies already routed events.
// The benchmark includes final query projection but excludes host transfers and routing.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cmath>
constexpr int K=131072,steps=32,threads=128;
__constant__ float weights[4000];
#define CK(x) do{cudaError_t rc=(x);if(rc!=cudaSuccess){fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(rc));exit(1);}}while(0)
template<int n,bool gru,int banks>
__global__ void run24(const unsigned char* __restrict__ src,unsigned char* __restrict__ dst){
 constexpr int f=140, b=f*n, o=gru?3*n*(f+n+1):b+4*n;
 int tid=blockIdx.x*blockDim.x+threadIdx.x;
 float v[banks][n]={};
 unsigned bits[banks]={};
 int raw[banks]={};
 #pragma unroll 1
 for(int t=0;t<=steps;t++){
  #pragma unroll
  for(int z=0;z<banks;z++){
   unsigned e=src[t*K+tid+z*(K/banks)];
   int x=e&7;float a=float(e>>3);
   if constexpr(n==1){if(t<steps)raw[z]=x;}
   else if constexpr(gru){
    float next[n];
    #pragma unroll
    for(int j=0;j<n;j++){
     float r[3]={};
     #pragma unroll
     for(int l=0;l<3;l++){
      #pragma unroll
      for(int i=0;i<n;i++)r[l]+=v[z][i]*weights[3*b+3*n*(1+i)+l*n+j];
     }
     float p[3];
     #pragma unroll
     for(int l=0;l<3;l++)p[l]=weights[3*b+l*n+j]+a*weights[3*x*n+l*n+j];
     float keep=1.f/(1.f+expf(-p[0]-r[0])),reset=1.f/(1.f+expf(-p[1]-r[1]));
     next[j]=keep*v[z][j]+(1.f-keep)*tanhf(p[2]+reset*r[2]);
    }
    #pragma unroll
    for(int j=0;j<n;j++)v[z][j]=next[j];
   }else{
    unsigned next=0;
    #pragma unroll
    for(int j=0;j<n;j++){
     float u=weights[b+j]+weights[x*n+j]*a+weights[b+n+j]*float((bits[z]>>((j+1)%n))&1);
     float g=fminf(1.f,fmaxf(0.f,fabsf(u)-weights[b+2*n+j]));
     v[z][j]+=g*(copysignf(3.f,u)-v[z][j]);
     next|=unsigned(v[z][j]>weights[b+3*n+j])<<j;
    }
    bits[z]=next;
   }
  }
 }
 #pragma unroll
 for(int z=0;z<banks;z++){
  int best=raw[z];float top=-INFINITY;
  if constexpr(n!=1){
   #pragma unroll
   for(int c=0;c<4;c++){
    float score=0;
    #pragma unroll
    for(int j=0;j<n;j++)score+=weights[o+c*n+j]*(gru?v[z][j]:float((bits[z]>>j)&1));
    if(score>=top){best=c;top=score;}
   }
  }
  dst[tid+z*(K/banks)]=best;
 }
}
template<int n,bool gru,int banks>
void measure(unsigned char *x,unsigned char *y,const unsigned char*ref,int sm){
 constexpr int blocks=K/(threads*banks);
 static_assert(blocks*threads*banks==K);
 auto kernel=run24<n,gru,banks>;
 int active=0;cudaFuncAttributes attr{};
 CK(cudaFuncGetAttributes(&attr,kernel));
 CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,kernel,threads,0));
 cudaEvent_t start,stop;CK(cudaEventCreate(&start));CK(cudaEventCreate(&stop));
 std::vector<float> times;
 for(int i=-5;i<50;i++){
  CK(cudaEventRecord(start));
  run24<n,gru,banks><<<blocks,threads>>>(x,y);
  CK(cudaGetLastError());CK(cudaEventRecord(stop));CK(cudaEventSynchronize(stop));
  float ms;CK(cudaEventElapsedTime(&ms,start,stop));if(i>=0)times.push_back(ms*1000);
 }
 CK(cudaEventDestroy(start));CK(cudaEventDestroy(stop));
 std::vector<unsigned char> out(K);CK(cudaMemcpy(out.data(),y,K,cudaMemcpyDeviceToHost));
 int hits=0;for(int i=0;i<K;i++)hits+=out[i]==ref[i];
 std::sort(times.begin(),times.end());
 printf("%s,%d,%d,%d,%zu,%d,%d,%d,%d,%.3f,%.3f\n",n==1?"direct":gru?"gru":"snn",n,banks,attr.numRegs,attr.localSizeBytes,active,blocks,sm*active,hits,times[24],times[47]);
}
template<int n,bool gru>
void panel(unsigned char*x,unsigned char*y,const unsigned char*ref){
 char path[64];snprintf(path,sizeof(path),"cap24-%s%d-k1.f32le",gru?"gru":"snn",n);
 constexpr int count=gru?3*n*(140+n+1)+4*n:148*n;
 if constexpr(n!=1){
  float host[count];FILE*f=fopen(path,"rb");
  if(!f||fread(host,sizeof(float),count,f)!=count||fgetc(f)!=EOF){fprintf(stderr,"bad file %s\n",path);exit(2);}
  fclose(f);CK(cudaMemcpyToSymbol(weights,host,sizeof(host)));
 }
 int sm;CK(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,0));
 measure<n,gru,1>(x,y,ref,sm);measure<n,gru,2>(x,y,ref,sm);measure<n,gru,4>(x,y,ref,sm);
}
int main(){
 std::vector<unsigned char> data((steps+1)*K),ref(K);
 uint32_t s=1;auto next=[&](){s=1664525u*s+1013904223u;return s>>8;};
 for(int t=0;t<=steps;t++)for(int i=0;i<K;i++){
  int val=t==steps?4:next()%4;data[t*K+i]=val+8*(7+next()%5);
  if(t==steps-1)ref[i]=val;
 }
 unsigned char*x,*y;CK(cudaMalloc(&x,data.size()));CK(cudaMalloc(&y,K));
 CK(cudaMemcpy(x,data.data(),data.size(),cudaMemcpyHostToDevice));
 puts("model,width,banks_per_thread,registers,local_bytes,blocks_per_sm,blocks,resident_block_ceiling,correct,p50_us,p95_us");
 panel<1,false>(x,y,ref.data());panel<8,false>(x,y,ref.data());panel<4,true>(x,y,ref.data());
 CK(cudaFree(x));CK(cudaFree(y));
}
