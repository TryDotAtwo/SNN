// Keep the relay's register budget and on-chip weight layout independent of
// the direct and intra-block kernels in hybrid_ring_fast.cu.
#include "hybrid_ring_config.cuh"

extern "C" const void* hybrid_relay_production() {
    using namespace hybrid_ring;
    return reinterpret_cast<const void*>(global_ring_kernel<12, tiles, groups, inputs>);
}

extern "C" const void* hybrid_relay_trace() {
    using namespace hybrid_ring;
    return reinterpret_cast<const void*>(global_ring_trace_kernel<12, tiles, groups, inputs>);
}

extern "C" std::size_t hybrid_relay_shared_bytes(int physical_warps_per_block) {
    using namespace hybrid_ring;
    return fast_warp::ring_shared_bytes(tiles, groups, inputs, 32 * physical_warps_per_block, 12);
}
