#pragma once

#include "mixed_warp_check.hpp"
#include <cuda_fp16.h>

#ifndef FAST_ALTERNATE_FANIN
#define FAST_ALTERNATE_FANIN 0
#endif
#ifndef FAST_ADAPT_CURRENT
#define FAST_ADAPT_CURRENT 0
#endif
#ifndef FAST_LIF_LEAK
#define FAST_LIF_LEAK 0.75f
#endif

namespace fast_reference {

constexpr int matrix = 16 * 16;
constexpr int cells = 16 * 8;

inline int weight_stride(int modules, int sources) {
    return modules * (matrix * sources + cells);
}

inline int device_cell(int row, int col) {
    const int lane = 4 * (row % 8) + col / 2;
    const int slot = 2 * (row / 8) + col % 2;
    return slot * 32 + lane;
}

inline float half_round(float x) { return __half2float(__float2half_rn(x)); }

inline float half_fma(float a, float b, float c) {
    // All operands are exactly binary16. Round the exact small-dyadic result
    // directly to binary16, avoiding an intermediate binary32 rounding.
    return __half2float(__double2half(double(a) * double(b) + double(c)));
}

// CPU state is laid out as [module][row][column], independently of the
// device fragments. A spike at [r,c] becomes B[k,j] with k=8*(r/8)+c,
// j=r%8. Scatter it along column j of every tile it projects to.
inline void simulate(int modules, int sources, int model, int steps, const float* slab,
                     std::vector<float>& voltage, std::vector<uint32_t>& spikes) {
    const int n = modules * cells;
    const int dynamics = model % 3;
    const bool half = model >= 3;
    const float half_leak = half_round(FAST_LIF_LEAK);
    const float* slot_bias = slab + modules * sources * matrix;
    std::vector<float> bias(n), input(n), current(n), adaptation(n);
    voltage.assign(n, 0.0f);
    spikes.assign(n, 0);
    for (int m = 0; m < modules; ++m)
        for (int r = 0; r < 16; ++r)
            for (int col = 0; col < 8; ++col)
                bias[m * cells + 8 * r + col] = slot_bias[m * cells + device_cell(r, col)];

    for (int step = 0; step < steps; ++step) {
        input = bias;
        for (int dst = 0; dst < modules; ++dst) {
            const int fanin = sources - (FAST_ALTERNATE_FANIN && sources > 1 && dst % 2 == 1);
            for (int tap = 0; tap < fanin; ++tap) {
                const int src = (dst + tap + 1) % modules;
                const float* a = slab + (dst * sources + tap) * matrix;
                for (int src_cell = 0; src_cell < cells; ++src_cell) {
                    if (!spikes[src * cells + src_cell]) continue;
                    const int src_row = src_cell / 8, src_col = src_cell % 8;
                    const int j = src_row % 8, k = (src_row / 8) * 8 + src_col;
                    for (int r = 0; r < 16; ++r)
                        input[dst * cells + 8 * r + j] += a[16 * r + k];
                }
            }
        }
        for (int p = 0; p < n; ++p) {
            float drive = input[p];
            if (dynamics >= 1) {
                const float sum = current[p] + drive;
                current[p] = half ? half_round(0.5f * half_round(sum)) : 0.5f * sum;
                drive = current[p];
            }
            if (dynamics == 2) {
                const float jump = float(spikes[p]) * 0.125f;
                adaptation[p] = half ? half_fma(0.75f, adaptation[p], jump) : std::fma(0.75f, adaptation[p], jump);
                if (FAST_ADAPT_CURRENT && half)
                    drive = half_fma(-0.25f, adaptation[p], drive);
            }
            const float u = half ? half_fma(half_leak, voltage[p], drive) : std::fma(0.75f, voltage[p], drive);
            const float threshold = 1.0f + adaptation[p];
            spikes[p] = u >= (half ? half_round(threshold) : threshold);
            voltage[p] = spikes[p] ? 0.0f : u;
        }
    }
}

} // namespace fast_reference

inline std::vector<float> fast_weights(int modules, int sources, int /*model*/, int warps, uint32_t seed) {
    using fast_reference::cells;
    using fast_reference::matrix;
    using mixed_reference::hash;
    const int stride = fast_reference::weight_stride(modules, sources);
    std::vector<float> all(size_t(warps) * stride);
    // Keep the variance of a neuron's signed input comparable across fan-in.
    // Each MMA partial, including bias, is exactly representable even with
    // an FP16 accumulator: at unit 1/64 the absolute bound is 3.125, and at
    // units 1/128 or 1/256 it is at most 5.125 for the supported K<=8.
    const int scale = sources == 1 ? 1 : sources <= 4 ? 2 : 4;
    for (int w = 0; w < warps; ++w) {
        const uint32_t salt = hash(seed + uint32_t(w));
        float* slab = all.data() + size_t(w) * stride;
        float* biases = slab + modules * sources * matrix;
        for (int m = 0; m < modules; ++m) {
            for (int tap = 0; tap < sources; ++tap) {
                const int src = (m + tap + 1) % modules;
                const uint32_t edge = hash(salt ^ hash(uint32_t(m * 32 + src)));
                for (int p = 0; p < matrix; ++p) {
                    const uint32_t h = hash(edge + uint32_t(p));
                    const int sign = (h >> 31) ? -1 : 1;
                    const int mag = 1 + int(h & 7u);
                    slab[(m * sources + tap) * matrix + p] = float(sign * mag) / (64 * scale);
                }
            }
            const uint32_t module_salt = hash(salt ^ (0xa73fc09bu + uint32_t(m)));
            const int tonic = int(module_salt % cells);
            for (int p = 0; p < cells; ++p) {
                const uint32_t h = hash(module_salt + uint32_t(p));
                const int numerator = (p == tonic) ? 72 : 8 + int(h % 21u);
                biases[m * cells + p] = float(numerator) / 64;
            }
        }
    }
    return all;
}

inline bool fast_check_oracle(int modules, int sources, int model, int warps, int steps, uint32_t /*seed*/,
                              const float* weights, const float* out_v, const uint32_t* out_spikes) {
    using namespace fast_reference;
    const int n = modules * cells;
    std::vector<float> voltage;
    std::vector<uint32_t> spikes;
    for (int w = 0; w < warps; ++w) {
        simulate(modules, sources, model, steps, weights + size_t(w) * weight_stride(modules, sources),
                 voltage, spikes);
        for (int m = 0; m < modules; ++m) {
            for (int r = 0; r < 16; ++r) {
                for (int col = 0; col < 8; ++col) {
                    const int i = m * cells + 8 * r + col;
                    const size_t j = size_t(w) * n + m * cells + device_cell(r, col);
                    if (mixed_reference::bits(voltage[i]) == mixed_reference::bits(out_v[j]) &&
                        spikes[i] == out_spikes[j]) continue;
                    std::fprintf(stderr, "oracle mismatch T=%d K=%d model=%d ticks=%d warp=%d tile=%d "
                                 "row=%d col=%d: voltage expected %.9g (0x%08x), got %.9g (0x%08x); "
                                 "spike expected %u, got %u\n", modules, sources, model, steps, w, m, r, col,
                                 voltage[i], mixed_reference::bits(voltage[i]), out_v[j],
                                 mixed_reference::bits(out_v[j]), spikes[i], out_spikes[j]);
                    return false;
                }
            }
        }
    }
    return true;
}
