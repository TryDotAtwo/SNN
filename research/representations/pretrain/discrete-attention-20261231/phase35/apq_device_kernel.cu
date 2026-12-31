#include "apq_device_state.h"
// One independent state owner per CTA. All work arrays allocated by host at
// admission; interval uncertainty stalls only its sequence, never truncates.
// Host must use exact replay and fallback contract before resumption.
// This CUDA wrapper must be compiled and tested on real device; CPU emulator
// alone does not establish GPU correctness/performance.
template<class F,class Count>
__global__ void apq_generate_kernel(APQModelD model,APQSeqD<F,Count>*seq,uint32_t count){
 uint32_t i=blockIdx.x;if(i>=count)return;auto&s=seq[i];
 __shared__ int proceed;
 for(;;){
  if(threadIdx.x==0){proceed=0;if(s.status==0&&s.len<s.goal&&s.prepare(model))proceed=1;}
  __syncthreads();if(!proceed)return;
  for(int y=threadIdx.x;y<256;y+=blockDim.x)s.scores[y]=s.score(model,y);
  __syncthreads();
  if(threadIdx.x==0){int y=s.rank();if(y<0){s.status=1;s.rank_fail++;}else{s.fast_rank++;s.posterior(model,y);}}
  __syncthreads();
 }
}
template<class F,class Count>
__global__ void apq_resume_kernel(APQModelD model,APQSeqD<F,Count>*seq,uint32_t id,uint64_t epoch,uint8_t y,const uint8_t*row,int*ok){
 if(blockIdx.x==0&&threadIdx.x==0)*ok=seq[id].fallback(model,epoch,y,row);
}
// Explicit instantiated support with caller-selected count width and float
// precision. Consumer GPU speed/occupancy have not yet been measured.
template __global__ void apq_generate_kernel<float,uint32_t>(APQModelD,APQSeqD<float,uint32_t>*,uint32_t);
template __global__ void apq_generate_kernel<double,uint32_t>(APQModelD,APQSeqD<double,uint32_t>*,uint32_t);
template __global__ void apq_generate_kernel<float,uint64_t>(APQModelD,APQSeqD<float,uint64_t>*,uint32_t);
template __global__ void apq_generate_kernel<double,uint64_t>(APQModelD,APQSeqD<double,uint64_t>*,uint32_t);
template __global__ void apq_resume_kernel<float,uint32_t>(APQModelD,APQSeqD<float,uint32_t>*,uint32_t,uint64_t,uint8_t,const uint8_t*,int*);
template __global__ void apq_resume_kernel<double,uint32_t>(APQModelD,APQSeqD<double,uint32_t>*,uint32_t,uint64_t,uint8_t,const uint8_t*,int*);
template __global__ void apq_resume_kernel<float,uint64_t>(APQModelD,APQSeqD<float,uint64_t>*,uint32_t,uint64_t,uint8_t,const uint8_t*,int*);
template __global__ void apq_resume_kernel<double,uint64_t>(APQModelD,APQSeqD<double,uint64_t>*,uint32_t,uint64_t,uint8_t,const uint8_t*,int*);
