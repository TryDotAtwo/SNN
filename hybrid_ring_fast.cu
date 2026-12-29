// Compile this translation unit with nvcc --maxrregcount=168. On sm_86 the
// nvcc frontend also uses that option when generating the register-only loop.
#include "hybrid_ring_config.cuh"

extern "C" const void* hybrid_relay_production();
extern "C" const void* hybrid_relay_trace();

extern "C" const void* hybrid_ring_fast_production() {
    using namespace hybrid_ring;
    return reinterpret_cast<const void*>(ring_kernel<9, tiles, groups, inputs>);
}

extern "C" const void* hybrid_ring_fast_trace() {
    using namespace hybrid_ring;
    return reinterpret_cast<const void*>(ring_trace_kernel<9, tiles, groups, inputs>);
}

extern "C" const void* hybrid_global_production(int route) {
    using namespace hybrid_ring;
    if (route == 10) return reinterpret_cast<const void*>(global_ring_kernel<10, tiles, groups, inputs>);
    if (route == 11) return reinterpret_cast<const void*>(global_ring_kernel<11, tiles, groups, inputs>);
    if (route == 12) return hybrid_relay_production();
    return nullptr;
}

extern "C" std::size_t hybrid_global_shared_bytes(int warps_per_block) {
    using namespace hybrid_ring;
    return fast_warp::ring_shared_bytes(tiles, groups, inputs, 32 * warps_per_block, 11);
}

extern "C" const void* hybrid_global_trace(int route) {
    using namespace hybrid_ring;
    if (route == 10) return reinterpret_cast<const void*>(global_ring_trace_kernel<10, tiles, groups, inputs>);
    if (route == 11) return reinterpret_cast<const void*>(global_ring_trace_kernel<11, tiles, groups, inputs>);
    if (route == 12) return hybrid_relay_trace();
    return nullptr;
}
