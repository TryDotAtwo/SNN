#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <stdexcept>

namespace event_panel {
// At most 1059840 * 100 spikes per clip. Warp partials fit in uint32.
template<class T>
__global__ void tally(const T* data, int elements, unsigned long long* counter) {
    unsigned n = 0;
    for (int i = threadIdx.x + blockDim.x * blockIdx.x; i < elements; i += blockDim.x * gridDim.x)
        n += static_cast<unsigned>(data[i]);
    for (int d = 16; d; d >>= 1) n += __shfl_down_sync(0xffffffffu, n, d);
    if ((threadIdx.x & 31) == 0) atomicAdd(counter, static_cast<unsigned long long>(n));
}
inline void report(const char* path, unsigned samples, unsigned long long* totals, bool layered) {
    unsigned long long n[2]{};
    if (cudaMemcpy(n, totals, sizeof(n), cudaMemcpyDeviceToHost) != cudaSuccess)
        throw std::runtime_error("spike census download failed");
    std::ofstream f;
    f.exceptions(std::ios::badbit | std::ios::failbit);
    f.open(path);
    f << "samples,hidden_spikes,first_layer,second_layer\n" << samples << ',' << n[0]+n[1] << ',';
    if (layered) f << n[0] << ',' << n[1];
    else f << ',';
    f << '\n';
    f.close();
}
} // namespace event_panel
