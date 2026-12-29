#include <cuda_runtime.h>

#include <cstdio>

int main() {
    cudaDeviceProp device{};
    const cudaError_t error = cudaGetDeviceProperties(&device, 0);
    if (error != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(error));
        return 1;
    }
    std::puts("gpu,sm,sms,registers_per_sm,registers_per_block,max_threads_per_sm,max_threads_per_block,max_blocks_per_sm,shared_bytes_per_sm,shared_optin_per_block,l2_bytes,vram_bytes,memory_bus_bits");
    std::printf("%s,%d%d,%d,%d,%d,%d,%d,%d,%zu,%zu,%d,%zu,%d\n",
                device.name, device.major, device.minor, device.multiProcessorCount,
                device.regsPerMultiprocessor, device.regsPerBlock, device.maxThreadsPerMultiProcessor,
                device.maxThreadsPerBlock, device.maxBlocksPerMultiProcessor,
                device.sharedMemPerMultiprocessor, device.sharedMemPerBlockOptin,
                device.l2CacheSize, device.totalGlobalMem, device.memoryBusWidth);
}
