#include "hybrid_ring_config.cuh"
#include "hybrid_cta_layout.hpp"

extern "C" const void* hybrid_ring_fast_production();
extern "C" const void* hybrid_global_production(int mode);
extern "C" size_t hybrid_global_shared_bytes(int warps_per_block);
extern "C" size_t hybrid_relay_shared_bytes(int physical_warps);

namespace hybrid_ring {
const void* production_kernel(int mode) {
    switch (mode) {
    case 0: return (const void*) hybrid_add_kernel<tiles,groups,inputs>;
    case 1: return (const void*) ring_kernel<1,tiles,groups,inputs>;
    case 2: return (const void*) ring_kernel<2,tiles,groups,inputs>;
    case 3: return (const void*) ring_kernel<3,tiles,groups,inputs>;
    case 4: return (const void*) ring_kernel<4,tiles,groups,inputs>;
    case 5: return (const void*) ring_kernel<5,tiles,groups,inputs>;
    case 6: return (const void*) ring_kernel<6,tiles,groups,inputs>;
    case 7: return (const void*) ring_kernel<7,tiles,groups,inputs>;
    case 8: return (const void*) ring_kernel<8,tiles,groups,inputs>;
    case 9: return hybrid_ring_fast_production();
    case 10:
    case 11:
    case 12: return hybrid_global_production(mode);
    default: return nullptr;
    }
}

size_t mode_bytes(int mode, int w) {
    if (mode == 12) return hybrid_relay_shared_bytes(w);
    if (global_mode(mode)) return hybrid_global_shared_bytes(w);
    return mode == 0 ? bytes(w,false) : fast_warp::ring_shared_bytes(tiles,groups,inputs,w*32,mode);
}

bool legal_width(int mode, int w) {
    const bool neighbors=(mode >= 2 && mode <= 5) || mode == 7 || mode == 9 || global_mode(mode);
    return compute_warps(mode,w) >= (neighbors ? 3 : 1) && w <= 32;
}
}

namespace {
struct GlobalMailboxes {
    uint32_t* device = nullptr;
    int capacity = 0;

    void reset(int blocks) {
        using warp_bench::cuda_check;
        if (capacity < blocks) {
            CUDA(cudaFree(device));
            CUDA(cudaMalloc(&device, hybrid_cta::allocation_bytes(blocks)));
            capacity = blocks;
        }
        // The subsequent start event and kernel are queued on this same stream.
        CUDA(cudaMemsetAsync(device, 0, hybrid_cta::allocation_bytes(blocks), nullptr));
    }
};
}

struct ShapeInfo { int t, c, e; unsigned tick_limit; };
extern "C" ShapeInfo ring_shape() {
    return {hybrid_ring::tiles,hybrid_ring::groups,hybrid_ring::inputs,hybrid_ring::max_ticks};
}

extern "C" warp_bench::MixedConfig ring_config(int mode, int w) {
    const auto* fn = hybrid_ring::production_kernel(mode);
    if (!fn || !hybrid_ring::legal_width(mode,w)) return {};
    return warp_bench::config(fn, w, hybrid_ring::mode_bytes(mode,w));
}

extern "C" int ring_compute_warps(int mode, int w) {
    if (mode < 0 || mode > 12 || !hybrid_ring::legal_width(mode,w)) return 0;
    return hybrid_ring::compute_warps(mode,w);
}

extern "C" int ring_launch_type(int mode) {
    return hybrid_ring::global_mode(mode) ? hybrid_ring::global_launch_type() : 0;
}
extern "C" size_t ring_mailbox_stride_bytes() {
    return hybrid_cta::stride_bytes;
}

extern "C" warp_bench::MixedResult ring_run(int mode, int w, int blocks, unsigned ticks,
                                            uint32_t seed, int readback) {
    using namespace hybrid_ring;
    const bool needs_generation = mode == 1 || mode == 2;
    if (!production_kernel(mode) || !legal_width(mode,w) || blocks < 1 ||
        ticks == 0 || (needs_generation && ticks > max_ticks) || readback < 0 || readback > 1) {
        std::fprintf(stderr,"invalid ring launch mode=%d w=%d blocks=%d ticks=%u readback=%d\n",
                     mode,w,blocks,ticks,readback);
        std::exit(2);
    }
    warp_bench::KernelLaunch launch;
    if (global_mode(mode)) {
        const auto cfg = ring_config(mode, w);
        const int wave = cfg.sms * cfg.blocks_per_sm;
        if (blocks > wave || (mode != 10 && blocks < 2)) {
            std::fprintf(stderr,"invalid global grid mode=%d blocks=%d maximum_wave_blocks=%d\n",mode,blocks,wave);
            std::exit(2);
        }
        static GlobalMailboxes mail;
        mail.reset(blocks);
        launch = {&mail.device, global_launch_type() == 1, w - compute_warps(mode,w)};
    }
    return warp_bench::run({tiles,groups,inputs}, production_kernel(mode), cells, w, blocks, ticks, seed, readback,
        [](int warps,uint32_t s) { return hybrid_add_weights(tiles,groups,inputs,warps,s); },
        [](auto...) { return false; }, inputs, mode_bytes(mode,w), launch);
}
