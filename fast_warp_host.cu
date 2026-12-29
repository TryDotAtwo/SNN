#include "fast_warp.cuh"
#include "fast_warp_check.hpp"
#include "warp_wave_bench.cuh"

namespace {

template<int T, int K>
const void* choose_kernel(int fan_in, int model) {
    if (fan_in == K) {
        if (model == 0) return reinterpret_cast<const void*>(fast_warp_kernel<T, K, 0>);
        if (model == 1) return reinterpret_cast<const void*>(fast_warp_kernel<T, K, 1>);
        if (model == 2) return reinterpret_cast<const void*>(fast_warp_kernel<T, K, 2>);
        if (model == 3) return reinterpret_cast<const void*>(fast_warp_kernel<T, K, 3>);
        if (model == 4) return reinterpret_cast<const void*>(fast_warp_kernel<T, K, 4>);
        if (model == 5) return reinterpret_cast<const void*>(fast_warp_kernel<T, K, 5>);
        return nullptr;
    }
    if constexpr (K > 1) return choose_kernel<T, K - 1>(fan_in, model);
    return nullptr;
}

const void* kernel(int tiles, int fan_in, int model) {
    const void* ptr = nullptr;
    switch (tiles) {
        case 1: ptr = choose_kernel<1, 1>(fan_in, model); break;
        case 2: ptr = choose_kernel<2, 2>(fan_in, model); break;
        case 3: ptr = choose_kernel<3, 3>(fan_in, model); break;
        case 4: ptr = choose_kernel<4, 4>(fan_in, model); break;
        case 5: ptr = choose_kernel<5, 1>(fan_in, model); break;
        case 6: ptr = choose_kernel<6, 6>(fan_in, model); break;
        case 7: ptr = choose_kernel<7, 1>(fan_in, model); break;
        case 8: ptr = choose_kernel<8, 8>(fan_in, model); break;
        case 9: ptr = choose_kernel<9, 1>(fan_in, model); break;
        case 10: ptr = choose_kernel<10, 1>(fan_in, model); break;
        case 12: ptr = choose_kernel<12, 1>(fan_in, model); break;
        case 16: ptr = choose_kernel<16, 1>(fan_in, model); break;
    }
    if (!ptr) {
        std::fprintf(stderr, "unsupported T=%d K=%d state=%d\n", tiles, fan_in, model);
        std::exit(2);
    }
    return ptr;
}

} // namespace

extern "C" warp_bench::MixedConfig fast_config(int t, int k, int model, int block_warps) {
    return warp_bench::config(kernel(t, k, model), block_warps);
}

extern "C" warp_bench::MixedResult fast_run(int t, int k, int model, int block_warps, int blocks,
                                            unsigned ticks, uint32_t seed, int mode) {
    return warp_bench::run({t, k, model}, kernel(t, k, model), 128 * t, block_warps,
        blocks, ticks, seed, mode,
        [=](int warps, uint32_t s) { return fast_weights(t, k, model, warps, s); },
        [=](int warps, int steps, uint32_t s, const float* weights, const float* v, const uint32_t* spikes) {
            return fast_check_oracle(t, k, model, warps, steps, s, weights, v, spikes);
        });
}
