#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <utility>
#include <vector>

namespace warp_bench {

inline void cuda_check(cudaError_t status, const char* call) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", call, cudaGetErrorString(status));
        std::exit(2);
    }
}
#define CUDA(call) cuda_check((call), #call)

struct Outputs {
    float* voltage = nullptr;
    uint32_t* spikes = nullptr;
    size_t capacity = 0;

    void reserve(size_t n) {
        if (capacity >= n) return;
        CUDA(cudaFree(voltage));
        CUDA(cudaFree(spikes));
        CUDA(cudaMalloc(&voltage, n * sizeof(*voltage)));
        CUDA(cudaMalloc(&spikes, n * sizeof(*spikes)));
        capacity = n;
    }
};

struct Weights {
    int warps = 0;
    uint32_t seed = 0;
    float* device = nullptr;
    std::vector<float> host;

    template<class Generator>
    void prepare(int nwarps, uint32_t new_seed, Generator make_weights) {
        if (nwarps <= warps && new_seed == seed) return;
        host = make_weights(nwarps, new_seed);
        CUDA(cudaFree(device));
        CUDA(cudaMalloc(&device, host.size() * sizeof(float)));
        CUDA(cudaMemcpy(device, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice));
        warps = nwarps;
        seed = new_seed;
    }
};

struct Runner {
    cudaDeviceProp device{};
    cudaEvent_t start, end;
    Outputs output;
    // Some kernels share weights between state modes. Other graph families
    // need a distinct slab for every value of their third shape coordinate.
    std::map<std::array<int, 3>, Weights> weights;

    Runner() {
        int ordinal;
        CUDA(cudaGetDevice(&ordinal));
        CUDA(cudaGetDeviceProperties(&device, ordinal));
        CUDA(cudaEventCreate(&start));
        CUDA(cudaEventCreate(&end));
        int runtime, driver;
        CUDA(cudaRuntimeGetVersion(&runtime));
        CUDA(cudaDriverGetVersion(&driver));
        std::fprintf(stderr, "gpu=%s sm=%d.%d SMs=%d CUDA_runtime=%d driver_API=%d\n",
                     device.name, device.major, device.minor, device.multiProcessorCount, runtime, driver);
    }
};

// Independent kernel families use distinct slab layouts, even when their
// two integer shape coordinates match. Keep the cache private to this DSO.
static inline Runner& runner() {
    static Runner instance;
    return instance;
}

// C-layout records used by the Rust benchmark drivers.
struct MixedConfig {
    int sms, regs, local_bytes, shared_bytes, blocks_per_sm;
};
struct MixedResult {
    double elapsed_us;
    uint64_t last_spike_count, digest;
};

struct KernelLaunch {
    // Address of the optional trailing kernel argument, in CUDA runtime ABI.
    void* extra_arg = nullptr;
    bool cooperative = false;
    int communication_warps_per_block = 0;
};

static inline MixedConfig config(const void* kernel, int block_warps, size_t dynamic_bytes = 0) {
    auto& device = runner().device;
    cudaFuncAttributes attr;
    CUDA(cudaFuncGetAttributes(&attr, kernel));
    int blocks = 0;
    const size_t total_bytes = attr.sharedSizeBytes + dynamic_bytes;
    const size_t limit = std::max(device.sharedMemPerBlock, device.sharedMemPerBlockOptin);
    if (block_warps * 32 <= attr.maxThreadsPerBlock &&
        block_warps * 32 <= device.maxThreadsPerBlock && total_bytes <= limit) {
        if (total_bytes > device.sharedMemPerBlock) {
            // The opt-in limit must remain sufficient for every already selected
            // block size of this function. Launches use only dynamic_bytes.
            const int allowance = std::max(attr.maxDynamicSharedSizeBytes, int(dynamic_bytes));
            CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, allowance));
        }
        CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, block_warps * 32, dynamic_bytes));
    }
    return {device.multiProcessorCount, attr.numRegs, int(attr.localSizeBytes),
            int(total_bytes), blocks};
}

// mode 0 times the kernel, 1 returns a digest as well, 2 checks the scalar oracle.
template<class Generator, class Oracle>
static MixedResult run(std::array<int, 3> shape, const void* kernel, int neurons_per_warp,
                int block_warps, int blocks, unsigned ticks, uint32_t seed, int mode,
                Generator make_weights, Oracle check, int weight_variant = 0, size_t dynamic_bytes = 0,
                KernelLaunch launch = {}) {
    const int warps = blocks * (block_warps - launch.communication_warps_per_block);
    const size_t n = size_t(warps) * neurons_per_warp;
    auto& r = runner();
    auto& weights = r.weights[{shape[0], shape[1], weight_variant}];
    weights.prepare(warps, seed, make_weights);
    r.output.reserve(n);
    if (mode == 2) {
        CUDA(cudaMemset(r.output.voltage, 0xff, n * sizeof(float)));
        CUDA(cudaMemset(r.output.spikes, 0xff, n * sizeof(uint32_t)));
    }
    void* args[] = {&weights.device, &r.output.voltage, &r.output.spikes, &ticks, launch.extra_arg};
    CUDA(cudaEventRecord(r.start));
    if (launch.cooperative) {
        CUDA(cudaLaunchCooperativeKernel(kernel, dim3(blocks), dim3(block_warps * 32), args, dynamic_bytes, nullptr));
    } else {
        CUDA(cudaLaunchKernel(kernel, dim3(blocks), dim3(block_warps * 32), args, dynamic_bytes, nullptr));
    }
    CUDA(cudaEventRecord(r.end));
    CUDA(cudaEventSynchronize(r.end));
    float ms;
    CUDA(cudaEventElapsedTime(&ms, r.start, r.end));
    MixedResult result{double(ms) * 1000., 0, 0};
    if (mode == 0) return result;

    std::vector<float> voltage(n);
    std::vector<uint32_t> spikes(n);
    CUDA(cudaMemcpy(voltage.data(), r.output.voltage, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(spikes.data(), r.output.spikes, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (mode == 2 && !check(warps, int(ticks), seed, weights.host.data(), voltage.data(), spikes.data())) {
        std::fprintf(stderr, "CPU comparison failed for shape=%d:%d:%d warps=%d ticks=%u\n",
                     shape[0], shape[1], shape[2], warps, ticks);
        std::exit(3);
    }
    result.digest = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {
        uint32_t bits;
        std::memcpy(&bits, voltage.data() + i, sizeof(bits));
        result.digest = (result.digest ^ bits) * 1099511628211ULL;
        result.digest = (result.digest ^ spikes[i]) * 1099511628211ULL;
        result.last_spike_count += spikes[i];
    }
    return result;
}

} // namespace warp_bench
