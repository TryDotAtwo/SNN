#include <cuda_runtime.h>
#include "pda_device_core.h"
// Stable-address raw, unconstrained law. Exactly one 32-lane block
// per stream. Caller chooses counter width and validates horizon guard.
template<class C> __global__ void pda_raw(PdaPlan p,PdaState*states,C*N,C*counts,uint8_t*out,int B,uint32_t steps,int*status){
 int b=blockIdx.x,lane=threadIdx.x;if(b>=B||blockDim.x!=32)return;unsigned mask=0xffffffffu;
 size_t R=size_t(p.K+1)*p.S;N+=size_t(b)*R;counts+=size_t(b)*R*256;out+=size_t(b)*steps;PdaState s=states[b];
 for(uint32_t t=0;t<steps;t++){size_t i=pda_row<C>(p,s);PU n=N[i],a=0,k=0;int ok=pda_scale(p,s.q,n,a,k);if(!ok){if(lane==0){states[b]=s;status[b]=-int(t)-1;}return;}
  int use=0,y=-1;PU z=0;if(lane==0){use=rng_below(s.rng,a+k*n)<a;if(use)y=pda_base_draw(p,s.q,s.rng);else z=rng_below(s.rng,n);}
  use=__shfl_sync(mask,use,0);if(use)y=__shfl_sync(mask,y,0);
  else{z=__shfl_sync(mask,z,0);for(int w=0;w<8;w++){PU v=counts[i*256+w*32+lane],prefix=v;for(int d=1;d<32;d*=2){PU x=__shfl_up_sync(mask,prefix,d);if(lane>=d)prefix+=x;}PU total=__shfl_sync(mask,prefix,31);
    if(z<total){unsigned hits=__ballot_sync(mask,prefix>z&&prefix-v<=z);int j=__ffs(hits)-1;y=w*32+j;break;}z-=total;}}
  int pass=1;if(lane==0){if(y<0||y>255||!pda_observe(p,s,N,counts,y))pass=0;else out[t]=y;}
  pass=__shfl_sync(mask,pass,0);if(!pass){if(lane==0){states[b]=s;status[b]=-int(t)-1;}return;}
  s.q=__shfl_sync(mask,s.q,0);s.s=__shfl_sync(mask,s.s,0);__syncwarp(mask);
 }
 if(lane==0){states[b]=s;status[b]=int(steps);}
}
template<class C> __global__ void pda_trace(PdaPlan p,PdaState*state,C*N,C*counts,const uint8_t*raw,PdaFactor*output,int B,uint32_t steps,int*status){
 int b=blockIdx.x*blockDim.x+threadIdx.x;if(b>=B)return;size_t R=size_t(p.K+1)*p.S;N+=size_t(b)*R;counts+=size_t(b)*R*256;auto s=state[b];raw+=size_t(b)*steps;output+=size_t(b)*steps;
 for(uint32_t t=0;t<steps;t++){int y=raw[t];if(!pda_factor(p,s,N,counts,y,output[t])||!pda_observe(p,s,N,counts,y)){state[b]=s;status[b]=-int(t)-1;return;}}state[b]=s;status[b]=int(steps);
}
// Explicit launch ABI: buffers provided by caller and owned per stream.
// Off-machine arbitrary-integer scale or capacity violation is CPU fallback.
extern "C" cudaError_t pda_launch_raw(PdaPlan p,PdaState*s,void*n,void*c,uint8_t*out,int B,uint32_t steps,int*status,int width,cudaStream_t stream){
 if(B<=0||steps==0||steps>0x7fffffffU||!s||!n||!c||!out||!status)return cudaErrorInvalidValue;
 if(width==2)pda_raw<uint16_t><<<B,32,0,stream>>>(p,s,(uint16_t*)n,(uint16_t*)c,out,B,steps,status);
 else if(width==4)pda_raw<uint32_t><<<B,32,0,stream>>>(p,s,(uint32_t*)n,(uint32_t*)c,out,B,steps,status);
 else if(width==8)pda_raw<uint64_t><<<B,32,0,stream>>>(p,s,(uint64_t*)n,(uint64_t*)c,out,B,steps,status);
 else return cudaErrorInvalidValue;return cudaGetLastError();
}
extern "C" cudaError_t pda_launch_trace(PdaPlan p,PdaState*s,void*n,void*c,const uint8_t*raw,PdaFactor*out,int B,uint32_t steps,int*status,int width,cudaStream_t stream){
 if(B<=0||steps==0||steps>0x7fffffffU||!s||!n||!c||!raw||!out||!status)return cudaErrorInvalidValue;int blk=128,grid=(B+blk-1)/blk;
 if(width==2)pda_trace<uint16_t><<<grid,blk,0,stream>>>(p,s,(uint16_t*)n,(uint16_t*)c,raw,out,B,steps,status);
 else if(width==4)pda_trace<uint32_t><<<grid,blk,0,stream>>>(p,s,(uint32_t*)n,(uint32_t*)c,raw,out,B,steps,status);
 else if(width==8)pda_trace<uint64_t><<<grid,blk,0,stream>>>(p,s,(uint64_t*)n,(uint64_t*)c,raw,out,B,steps,status);
 else return cudaErrorInvalidValue;return cudaGetLastError();
}
