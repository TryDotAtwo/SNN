#ifndef FAST_LIF_LEAK
#define FAST_LIF_LEAK 0.9131f
#endif
#ifndef HYBRID_BUILD_TILE
#define HYBRID_BUILD_TILE 0
#endif
static_assert(HYBRID_BUILD_TILE >= 0 && HYBRID_BUILD_TILE <= 16);
#include "fast_warp.cuh"
#include "fast_warp_check.hpp"
#include "hybrid_add_check.hpp"
#include "warp_wave_bench.cuh"

namespace {

template<int T, int C>
const void* edges(int e) {
    if constexpr (C <= 4 * T) {
        switch (e) {
            case 2: return reinterpret_cast<const void*>(hybrid_add_kernel<T,C,2>);
            case 4: return reinterpret_cast<const void*>(hybrid_add_kernel<T,C,4>);
            case 16: return reinterpret_cast<const void*>(hybrid_add_kernel<T,C,16>);
        }
    }
    return nullptr;
}

template<int T, int C>
const void* choose(int groups, int e) {
    if constexpr (C == 0) {
        return groups == 0 ? reinterpret_cast<const void*>(fast_warp_kernel<T,1,3>) : nullptr;
    } else {
        if (groups == C) return edges<T,C>(e);
        return choose<T,C-1>(groups,e);
    }
}

template<int T>
const void* choose_tiles(int tiles, int groups, int e) {
    if (tiles == T) return choose<T,(4*T < 16 ? 4*T : 16)>(groups,e);
    if constexpr (T > 1) return choose_tiles<T-1>(tiles,groups,e);
    return nullptr;
}

const void* kernel(int t, int c, int e) {
#if HYBRID_BUILD_TILE
    constexpr int tile = HYBRID_BUILD_TILE;
    const void* ptr = t == tile ? choose<tile,(4*tile < 16 ? 4*tile : 16)>(c,e) : nullptr;
#else
    const void* ptr = choose_tiles<16>(t,c,e);
#endif
    if (!ptr) {
        std::fprintf(stderr,"unsupported T=%d C=%d E=%d\n",t,c,e);
        std::exit(2);
    }
    return ptr;
}

} // namespace

extern "C" warp_bench::MixedConfig hybrid_config(int t, int c, int e, int w) {
    if (HYBRID_BUILD_TILE && t != HYBRID_BUILD_TILE) return {0,0,0,0,0};
    return warp_bench::config(kernel(t,c,e), w, fast_warp::hybrid_shared_bytes(t,c,e,w*32));
}

extern "C" warp_bench::MixedResult hybrid_run(int t, int c, int e, int w, int blocks,
                                               unsigned ticks, uint32_t seed, int mode) {
    return warp_bench::run({t,c,e}, kernel(t,c,e), t*128+c*32, w, blocks, ticks, seed, mode,
        [=](int warps, uint32_t s) {
            if (c==0) return fast_weights(t,1,3,warps,s);
            return hybrid_add_weights(t,c,e,warps,s);
        },
        [=](int warps,int steps,uint32_t s,const float* weights,const float* v,const uint32_t* spikes) {
            if (c==0) return fast_check_oracle(t,1,3,warps,steps,s,weights,v,spikes);
            return hybrid_add_check_oracle(t,c,e,warps,steps,s,weights,v,spikes);
        }, c==0 ? 0 : e, fast_warp::hybrid_shared_bytes(t,c,e,w*32));
}
