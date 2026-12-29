#pragma once
// Training only, included after cube_local_train.cuh. Keep fresh separate:
// project() overwrites cached in place with dL/dcached.
namespace path25 {

// <<<grid(n), threads>>>. All rate arrays have layout [length][2][n].
__global__ void route_features(const float* fresh, const shape::Region* regions,
                               const unsigned* active, int length, float* cached) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    const unsigned mask = active[local_block(regions[r])];
    for (int s = 0; s < length;) {
        const int end = local_end(mask, s, length);
        const float first = fresh[s*cube_features + r];
        const float last = fresh[s*cube_features + n + r];
        for (int j = s; j < end; ++j) {
            cached[j*cube_features + r] = first;
            cached[j*cube_features + n + r] = last;
        }
        s = end;
    }
}

// <<<dim3(shape::blocks, length), 32>>>. One warp per (block, step).
// For c_s = c_{s-1} + gate_s * (fresh_s - c_{s-1}), the partial w.r.t.
// gate_s propagates up to the next hard refresh, even when gate_s = 0.
// The root is fixed. Credit is summed, without a minibatch divisor.
__global__ void route_credit(const float* fresh, const float* grad, const shape::Region*,
                             const unsigned* active, int length, float* credit) {
    // repack_desktop assigns consecutive, balanced ROI intervals to blocks.
    static_assert(region_graph::desktop_layout && n <= 32 * shape::blocks);
    const int block = blockIdx.x, s = blockIdx.y, lane = threadIdx.x;
    if (s == 0) {
        if (!lane) credit[block] = 0.f;
        return;
    }
    const unsigned mask = active[block];
    // Bit zero is always set. Exclude s itself from the previous source.
    const int prev = 31 - __clz(mask & ((1u << s) - 1u));
    const int end = local_end(mask, s, length);
    const int r = block*n/shape::blocks + lane;
    float g = 0.f;
    if (r < (block+1)*n/shape::blocks) {
        float first = 0.f, last = 0.f;
        for (int j = s; j < end; ++j) {
            first += grad[j*cube_features + r];
            last += grad[j*cube_features + n + r];
        }
        g = (fresh[s*cube_features + r] - fresh[prev*cube_features + r]) * first
          + (fresh[s*cube_features + n + r] - fresh[prev*cube_features + n + r]) * last;
    }
    #pragma unroll
    for (int d = 16; d; d >>= 1) g += __shfl_down_sync(0xffffffffu, g, d);
    if (!lane) credit[s*shape::blocks + block] = g;
}
} // namespace path25
