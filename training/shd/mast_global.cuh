// One four-output linear readout. Each cell contributes its last two spikes.
constexpr int global_n=shape::neurons, global_blocks=(global_n+255)/256;
constexpr float global_scale=1.f/16384;
__device__ inline float recent_count(const half*tape,full_shd::Thresholds cut,int c){
 float u=full_shd::threshold_float(cut,full_shd::threshold_module(c));
 return float(__half2float(tape[(T-2)*global_n+c])>=u)+float(__half2float(tape[(T-1)*global_n+c])>=u);
}
__device__ inline float global_reduce(float v){
 __shared__ float partial[8];
 int lane=threadIdx.x%32;
 for(int j=16;j;j/=2)v+=__shfl_down_sync(~0u,v,j);
 if(!lane)partial[threadIdx.x/32]=v;
 __syncthreads();
 v=lane<8?partial[lane]:0;
 __syncthreads();
 for(int j=4;j;j/=2)v+=__shfl_down_sync(~0u,v,j);
 return v;
}
__global__ void global_partial(const half*tape,full_shd::Thresholds cut,const float*w,float*out){
 int c=blockIdx.x*256+threadIdx.x;
 float count=c<global_n?recent_count(tape,cut,c):0;
 #pragma unroll
 for(int j=0;j<4;j++){
  float sum=global_reduce(c<global_n?count*w[j*global_n+c]:0);
  if(!threadIdx.x)out[j*global_blocks+blockIdx.x]=sum;
 }
}
__global__ void global_finish(const float*w,float*y,const float*x,float*g){
 int j=blockIdx.x;float v=0;
 for(int i=threadIdx.x;i<global_blocks;i+=256)v+=y[4+j*global_blocks+i];
 float score=w[4*global_n+j]+global_scale*global_reduce(v);
 if(!threadIdx.x){
  y[j]=.5f+score/3;
  if(g)g[4*global_n+j]+=(score-3*(x[D+j]-.5f))*.25f;
 }
}
__global__ void global_back(const half*tape,full_shd::Thresholds cut,const float*w,const float*x,const float*y,float*g,float*err){
 int c=blockIdx.x*256+threadIdx.x;if(c>=global_n)return;
 float count=recent_count(tape,cut,c),v=0;
 #pragma unroll
 for(int j=0;j<4;j++){
  float d=.75f*(y[j]-x[D+j])*global_scale;
  g[j*global_n+c]+=count*d;
  v+=w[j*global_n+c]*d;
 }
 err[(T-2)*global_n+c]=err[(T-1)*global_n+c]=v;
}
void global_head(const half*tape,full_shd::Thresholds cut,const float*x,float*y,float*p,float*g,float*err){
 auto w=p+enc_count;auto dw=g?g+enc_count:nullptr;
 global_partial<<<global_blocks,256>>>(tape,cut,w,y+4);
 global_finish<<<4,256>>>(w,y,x,dw);
 if(g)global_back<<<global_blocks,256>>>(tape,cut,w,x,y,dw,err);
}
