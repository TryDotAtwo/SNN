#pragma once
struct MastLink {
 unsigned ready;
 float x[16];
 alignas(64) unsigned done[46];
 alignas(64) unsigned bits[2][998];
};
#ifdef MAST_DEVICE
#include <cuda/atomic>
__device__ __forceinline__ float* mast_exchange(const half* ext,unsigned* local,unsigned frame,bool relayWarp){
 auto q=(MastLink*)ext;
 __shared__ float values[16];
 unsigned l=threadIdx.x%32;
 asm volatile("barrier.sync 1, 416;" ::: "memory");
 if(relayWarp){
  if(l<12)local[l]=0;
  if(!l){
   if(frame)cuda::atomic_ref<unsigned,cuda::thread_scope_system>(q->done[blockIdx.x]).store(frame,cuda::memory_order_release);
   while(cuda::atomic_ref<unsigned,cuda::thread_scope_system>(q->ready).load(cuda::memory_order_acquire)<frame+1){}
  }
  __syncwarp();
  if(l<16)values[l]=((volatile float*)q->x)[l];
 }
 asm volatile("barrier.sync 1, 416;" ::: "memory");
 return values;
}
#endif
