#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

// Host-side scalar model. The tensor tiles here are ordinary row-major
// 16-by-8 spike matrices. Cells are converted to CUDA slots only at the
// boundary (or for the stimulus/bridge, which are defined in slot order).
namespace mixed_reference {

constexpr int lanes = 32;
constexpr int rows = 16;
constexpr int cols = 8;
constexpr int cells = rows * cols;
constexpr int cuda_degree = 5;
constexpr int tensor_weights = rows * rows + cols * cols;

inline int weight_stride(int c, int t) {
    return c * cuda_degree * lanes + t * tensor_weights + (c + 4 * t) * lanes;
}

inline uint32_t hash(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

// Sample signed FP16-exact dyadic weights. Some weights exceed threshold
// so the oracle exercises recurrent-only spikes with sparse stimulation.
inline float sample(uint32_t salt, uint32_t index, uint32_t strong_mask) {
    const uint32_t h = hash(salt + index);
    if ((h & strong_mask) == 0) return (65 + int((h >> 8) & 7u)) / 64.0f;
    int numerator = 1 + int((h >> 10) & 7u);
    if ((h >> 31) != 0) numerator = -numerator;
    return numerator / 64.0f;
}

// Convert a tensor's CUDA slot offset and lane to its row-major cell ID.
inline int tensor_cell(int d, int lane) {
    return (lane / 4 + 8 * (d / 2)) * cols + 2 * (lane % 4) + d % 2;
}

inline int cell_at(int c, int slot, int lane) {
    if (slot < c) return lanes * slot + lane;
    const int s = slot - c;
    return c * lanes + (s / 4) * cells + tensor_cell(s % 4, lane);
}

inline uint32_t bits(float value) {
    uint32_t b;
    std::memcpy(&b, &value, sizeof(b));
    return b;
}

// Scatter old spikes to their postsynaptic targets. A[r,k] multiplies
// S[k,j], while B[j,l] multiplies S[r,j] and contributes to output [r,l].
inline void add_local_inputs(int c, int t, const float* weights,
                             const std::vector<uint8_t>& fired, std::vector<float>& input) {
    for (int g = 0; g < c; ++g) {
        for (int src = 0; src < lanes; ++src) {
            if (!fired[g * lanes + src]) continue;
            for (int e = 0; e < cuda_degree; ++e) {
                const int dst = src ^ (1 << e);
                input[g * lanes + dst] += weights[(g * cuda_degree + e) * lanes + dst];
            }
        }
    }
    for (int m = 0; m < t; ++m) {
        const auto* a = weights + c * cuda_degree * lanes + m * tensor_weights;
        const auto* b = a + rows * rows;
        const int base = c * lanes + m * cells;
        for (int r = 0; r < rows; ++r) {
            for (int j = 0; j < cols; ++j) {
                if (!fired[base + r * cols + j]) continue;
                for (int dst_r = 0; dst_r < rows; ++dst_r)
                    input[base + dst_r * cols + j] += a[dst_r * rows + r];
                for (int dst_j = 0; dst_j < cols; ++dst_j)
                    input[base + r * cols + dst_j] += b[j * cols + dst_j];
            }
        }
    }
}

inline int bridge_slot(int c, int t, int slot) {
    const int module = slot < c ? slot : c + (slot - c) / 4;
    const int prev = (module + c + t - 1) % (c + t);
    if (prev < c) return prev;
    return c + 4 * (prev - c) + (slot < c ? 0 : (slot - c) % 4);
}

}  // namespace mixed_reference

inline std::vector<float> mixed_weights(int c, int t, int warps, uint32_t seed) {
    using namespace mixed_reference;
    const int stride = weight_stride(c, t);
    std::vector<float> all(size_t(warps) * stride);
    for (int w = 0; w < warps; ++w) {
        float* at = all.data() + size_t(w) * stride;
        const uint32_t base = hash(seed + uint32_t(w));
        for (int g = 0; g < c; ++g)
            for (int i = 0; i < cuda_degree * lanes; ++i)
                *at++ = sample(base, g * cuda_degree * lanes + i, 15u);
        for (int m = 0; m < t; ++m) {
            for (int side : {rows, cols}) {
                const uint32_t salt = hash(base ^ (0xf35a001u * side));
                for (int i = 0; i < side * side; ++i) {
                    const bool diagonal = i / side == i % side;
                    *at++ = diagonal ? 0.0f : sample(salt, m * side * side + i, 63u);
                }
            }
        }
        for (int s = 0; s < c + 4 * t; ++s) {
            const uint32_t salt = hash(base ^ (s < c ? 0x4b62da9u : 0xb7a12b9u));
            for (int lane = 0; lane < lanes; ++lane)
                *at++ = sample(salt, (s < c ? s : s - c) * lanes + lane, 3u);
        }
    }
    return all;
}

inline bool mixed_check_oracle(int c, int t, int warps, int steps, uint32_t /*seed*/,
                               const float* weights, const float* out_v, const uint32_t* out_spikes) {
    using namespace mixed_reference;
    const int slots = c + 4 * t;
    const int n = slots * lanes;
    for (int w = 0; w < warps; ++w) {
        const auto* local = weights + size_t(w) * weight_stride(c, t);
        const auto* bridge = local + c * cuda_degree * lanes + t * tensor_weights;
        std::vector<float> voltage(n), input(n);
        std::vector<uint8_t> spikes(n);
        for (int step = 0; step < steps; ++step) {
            std::fill(input.begin(), input.end(), 0.0f);
            add_local_inputs(c, t, local, spikes, input);
            for (int s = 0; s < slots; ++s) {
                const int src_slot = bridge_slot(c, t, s);
                // Invert the kernel's stimulus predicate: one lane per slot.
                const int stimulated = int((7u * unsigned(s) + unsigned(step)
                                         + unsigned(step) / 32u - unsigned(w)) % 32u);
                for (int l = 0; l < lanes; ++l) {
                    const int dst = cell_at(c, s, l);
                    if (c + t > 1 && spikes[cell_at(c, src_slot, l)])
                        input[dst] += bridge[s * lanes + l];
                    if (l == stimulated) input[dst] += 1.125f;
                }
            }
            for (int i = 0; i < n; ++i) {
                const float v = std::fma(0.75f, voltage[i], input[i]);
                spikes[i] = v >= 1.0f;
                voltage[i] = spikes[i] ? 0.0f : v;
            }
        }
        for (int s = 0; s < slots; ++s) {
            for (int l = 0; l < lanes; ++l) {
                const int i = cell_at(c, s, l);
                const size_t j = size_t(w) * n + s * lanes + l;
                if (bits(voltage[i]) == bits(out_v[j]) && spikes[i] == out_spikes[j]) continue;
                std::fprintf(stderr, "oracle mismatch C=%d T=%d ticks=%d warp=%d slot=%d lane=%d: "
                             "voltage expected %.9g (0x%08x), got %.9g (0x%08x); "
                             "spike expected %u, got %u\n", c, t, steps, w, s, l,
                             voltage[i], bits(voltage[i]), out_v[j], bits(out_v[j]),
                             unsigned(spikes[i]), out_spikes[j]);
                return false;
            }
        }
    }
    return true;
}
