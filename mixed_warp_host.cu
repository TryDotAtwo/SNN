#include "mixed_warp.cuh"
#include "mixed_warp_check.hpp"
#include "warp_wave_bench.cuh"

namespace {

template<int C>
const void* choose_tensor(int tensors) {
    switch (tensors) {
        case 0:
            if constexpr (C != 0) return reinterpret_cast<const void*>(mixed_warp_kernel<C, 0>);
            break;
        case 1: return reinterpret_cast<const void*>(mixed_warp_kernel<C, 1>);
        case 2: return reinterpret_cast<const void*>(mixed_warp_kernel<C, 2>);
        case 3: return reinterpret_cast<const void*>(mixed_warp_kernel<C, 3>);
        case 4: return reinterpret_cast<const void*>(mixed_warp_kernel<C, 4>);
    }
    return nullptr;
}

const void* choose_kernel(int cuda_groups, int tensors) {
    const void* kernel = nullptr;
    switch (cuda_groups) {
        case 0: kernel = choose_tensor<0>(tensors); break;
        case 1: kernel = choose_tensor<1>(tensors); break;
        case 2: kernel = choose_tensor<2>(tensors); break;
        case 3: kernel = choose_tensor<3>(tensors); break;
        case 4: kernel = choose_tensor<4>(tensors); break;
        case 5: kernel = choose_tensor<5>(tensors); break;
        case 6: kernel = choose_tensor<6>(tensors); break;
        case 7: kernel = choose_tensor<7>(tensors); break;
        case 8: kernel = choose_tensor<8>(tensors); break;
    }
    if (!kernel) {
        std::fprintf(stderr, "unsupported kernel C=%d T=%d\n", cuda_groups, tensors);
        std::exit(2);
    }
    return kernel;
}

} // namespace

extern "C" warp_bench::MixedConfig mixed_config(int c, int t, int block_warps) {
    return warp_bench::config(choose_kernel(c, t), block_warps);
}

extern "C" warp_bench::MixedResult mixed_run(int c, int t, int block_warps, int blocks,
                                              unsigned ticks, uint32_t seed, int mode) {
    return warp_bench::run({c, t, 0}, choose_kernel(c, t), (c + 4 * t) * 32, block_warps,
        blocks, ticks, seed, mode,
        [=](int warps, uint32_t s) { return mixed_weights(c, t, warps, s); },
        [=](int warps, int steps, uint32_t s, const float* weights, const float* v, const uint32_t* spikes) {
            return mixed_check_oracle(c, t, warps, steps, s, weights, v, spikes);
        });
}
