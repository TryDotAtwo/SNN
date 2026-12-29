#pragma once

// Inference-only cache; the persistent checkpoint and the optimizer stay FP32.
// The last index is always a lane. Read a whole MMA A fragment with one uint4.
namespace cube_half_slab {
struct alignas(16) Warp {
    uint4 rows[12][32];
    uint2 bias[12][32];
    uint2 edges[6][32];
    uint2 bias_return[6][32];
};
static_assert(sizeof(Warp) == 6144 * sizeof(__half));
} // namespace cube_half_slab
