// Report actual resources for the 46-block desktop geometry.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
int main() {
    cudaDeviceProp p{};
    if(cudaGetDeviceProperties(&p,0)!=cudaSuccess) return 1;
    printf("device=%s sm=%d sm_count=%d registers_per_sm=%d warp=%d shared_per_sm=%zu\n",
        p.name,10*p.major+p.minor,p.multiProcessorCount,p.regsPerMultiprocessor,p.warpSize,p.sharedMemPerMultiprocessor);
    return strcmp(p.name,"NVIDIA GeForce RTX 3070") || p.multiProcessorCount!=46;
}
