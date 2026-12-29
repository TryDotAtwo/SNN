#pragma once

#include "fast_warp_check.hpp"

namespace hybrid_reference {

inline int weight_stride(int t, int c, int edges) {
    return fast_reference::weight_stride(t, 1) + 32 * c * (edges + 2);
}

// Uniformly sample nonzero signed weights. All values are exactly FP16.
inline float signed_weight(uint32_t salt, uint32_t edge) {
    const uint32_t h = mixed_reference::hash(salt + edge);
    const int sign = h >> 31 ? -1 : 1;
    return float(sign * (1 + int(h & 7u))) / 64;
}

// One scalar membrane and previous-step spike per cell. The state arrays
// use external slot/lane indexing. Tensor multiplication is expressed as
// scatter from a physical source [row,col] without CUDA fragment packing.
inline void simulate(int t, int c, int edges, int steps, const float* w,
                     std::vector<float>& v, std::vector<uint32_t>& spikes) {
    using fast_reference::cells;
    using fast_reference::device_cell;
    using fast_reference::half_fma;
    const int tensor_n = t * cells;
    const int n = tensor_n + c * 32;
    const float* tensor_bias = w + t * 256;
    const float* incoming = tensor_bias + tensor_n;
    const float* cuda_bias = incoming + c * edges * 32;
    const float* outgoing = cuda_bias + c * 32;
    const float leak = fast_reference::half_round(FAST_LIF_LEAK);
    v.assign(n, 0.f);
    spikes.assign(n, 0);
    std::vector<float> drive(n);
    for (int step = 0; step < steps; ++step) {
        std::copy_n(tensor_bias, tensor_n, drive.begin());
        for (int dst = 0; dst < t; ++dst) {
            const int src = (dst + 1) % t;
            for (int r = 0; r < 16; ++r) {
                for (int col = 0; col < 8; ++col) {
                    if (!spikes[src * cells + device_cell(r, col)]) continue;
                    const int k = (r / 8) * 8 + col;
                    for (int post = 0; post < 16; ++post)
                        drive[dst * cells + device_cell(post, r % 8)] += w[256 * dst + 16 * post + k];
                }
            }
        }

        for (int g = 0; g < c; ++g) {
            for (int lane = 0; lane < 32; ++lane) {
                const int p = g * 32 + lane;
                drive[p] = half_fma(outgoing[p], float(spikes[tensor_n + p]), drive[p]);
                float sum = cuda_bias[p];
                for (int e = 0; e < edges; ++e) {
                    const int pair = (g / 2 + e) % (2 * t);
                    const int parity = (g + e / (2 * t)) % 2;
                    const int src_lane = lane ^ (e / (4 * t));
                    const int src = 32 * (2 * pair + parity) + src_lane;
                    if (spikes[src]) sum = half_fma(incoming[(g * edges + e) * 32 + lane], 1.0f, sum);
                }
                drive[tensor_n + p] = sum;
            }
        }
        for (int p = 0; p < n; ++p) {
            const float u = half_fma(leak, v[p], drive[p]);
            spikes[p] = u >= 1.0f;
            v[p] = spikes[p] ? 0.0f : u;
        }
    }
}

} // namespace hybrid_reference

inline std::vector<float> hybrid_add_weights(int t, int c, int edges, int warps, uint32_t seed) {
    if (c == 0) return fast_weights(t, 1, 3, warps, seed);
    const int base_stride = fast_reference::weight_stride(t, 1);
    const int stride = hybrid_reference::weight_stride(t, c, edges);
    std::vector<float> out(size_t(warps) * stride);
    for (int warp = 0; warp < warps; ++warp) {
        // The original generator's warp salt is hash(seed+warp). Generate
        // this warp's exact baseline in bounded host scratch.
        const auto base = fast_weights(t, 1, 3, 1, seed + uint32_t(warp));
        float* slab = out.data() + size_t(warp) * stride;
        std::copy(base.begin(), base.end(), slab);
        float* incoming = slab + base_stride;
        float* bias = incoming + c * edges * 32;
        float* outgoing = bias + c * 32;
        for (int g = 0; g < c; ++g) {
            const uint32_t salt = mixed_reference::hash((seed + uint32_t(warp)) ^
                                      mixed_reference::hash(0xb3ab27d9u + uint32_t(g)));
            const int tonic = int(salt & 31u);
            for (int lane = 0; lane < 32; ++lane) {
                const int p = 32 * g + lane;
                const uint32_t h = mixed_reference::hash(salt + uint32_t(lane));
                bias[p] = float(lane == tonic ? 72 : 8 + int(h % 21u)) / 64;
                outgoing[p] = hybrid_reference::signed_weight(salt ^ 0x3004bacdu, lane);
                for (int e = 0; e < edges; ++e)
                    incoming[(g * edges + e) * 32 + lane] = hybrid_reference::signed_weight(
                        salt ^ 0x7256b4c3u, 32 * e + lane);
            }
        }
    }
    return out;
}

inline bool hybrid_add_check_oracle(int t, int c, int edges, int warps, int steps, uint32_t /*seed*/,
                                    const float* weights, const float* out_v, const uint32_t* out_s) {
    const int n = 128 * t + 32 * c;
    std::vector<float> v;
    std::vector<uint32_t> spikes;
    for (int warp = 0; warp < warps; ++warp) {
        const float* slab = weights + size_t(warp) * hybrid_reference::weight_stride(t, c, edges);
        hybrid_reference::simulate(t, c, edges, steps, slab, v, spikes);
        for (int p = 0; p < n; ++p) {
            const size_t i = size_t(warp) * n + p;
            if (mixed_reference::bits(v[p]) == mixed_reference::bits(out_v[i]) && spikes[p] == out_s[i]) continue;
            std::fprintf(stderr, "hybrid mismatch T=%d C=%d E=%d ticks=%d warp=%d slot=%d lane=%d: "
                         "voltage expected %.9g got %.9g, spike expected %u got %u\n",
                         t, c, edges, steps, warp, p / 32, p % 32, v[p], out_v[i], spikes[p], out_s[i]);
            return false;
        }
    }
    return true;
}
