#pragma once

#include "shd_full_graph.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

namespace full_shd {
#ifdef SHD_EI
// Stable ordering of source regions. plan[0] bits 16..31 hold the cutoff.
__host__ __device__ inline unsigned ei_rank(unsigned r){
    unsigned x=(r+731u)*0x9e3779b9u;
    x=(x^(x>>16))*0x85ebca6bu;
    return (x^(x>>13))>>16;
}
__host__ __device__ inline int ei_sign(unsigned r,unsigned cutoff){
    return ei_rank(r)<cutoff?-1:1;
}
__host__ __device__ inline bool ei_local(unsigned source,const unsigned* rec){
    return source-rec[1]<(rec[0]&255u);
}
__host__ __device__ inline int ei_edge_sign(unsigned source,const unsigned* rec){
    return ei_local(source,rec)?1:ei_sign(source,rec[0]>>16);
}
#endif

#ifndef SHD_ROUTE_SCALE
#define SHD_ROUTE_SCALE 1
#endif
static_assert(SHD_ROUTE_SCALE == 1 || SHD_ROUTE_SCALE == 64);

inline constexpr int transport_slots = 64;
inline constexpr int transport_plan_stride = 4 + transport_slots;
inline constexpr unsigned transport_count_bits = 5;
inline constexpr unsigned transport_count_mask = (1u << transport_count_bits) - 1;
inline constexpr int transport_limit = 1023 / shd::full::portal_lanes;
static_assert(shd::full::portal_lanes == 30 && transport_limit == 34);
static_assert(transport_limit * SHD_ROUTE_SCALE * shd::full::portal_lanes <= 65535);
static_assert(8 * SHD_ROUTE_SCALE <= 1023);

constexpr size_t transport_mask_words(unsigned ticks) {
    return size_t(ticks) * shd::full::regions_count;
}
constexpr size_t transport_observation_words(unsigned ticks) {
    return size_t(ticks) * shd::full::warps * transport_slots;
}

struct FullTransport {
    uint32_t* published_masks = nullptr;  // [ticks][998], full recording for publications in this window
    uint32_t* observed = nullptr;         // [ticks][552][64], consumer-local time then logical warp
    unsigned tick_origin = 0;             // Absolute tick of row zero in this truncated window.
};

__host__ __device__ inline bool transport_tracing(FullTransport tr) { return tr.observed != nullptr; }
__host__ __device__ inline bool transport_valid(FullTransport tr) {
    return (tr.published_masks == nullptr) == (tr.observed == nullptr);
}
__host__ __device__ constexpr bool transport_ticks_valid(unsigned ticks, unsigned tick_origin = 0) {
    constexpr unsigned limit = 1u << (32 - transport_count_bits);
    return ticks > 0 && tick_origin < limit && ticks <= limit - tick_origin;
}

// Called only in training, by lane zero, at the original publication point.
// The original relay copies this 32-bit word opaquely. The mask tape has a
// single writer per entry and its readers run after the entire forward kernel.
__device__ inline unsigned transport_publish(FullTransport tr, unsigned sender_tick,
                                             unsigned source_roi, unsigned mask) {
    const unsigned tag = tr.tick_origin + sender_tick;
    if (tag == 0) return 0;
    if (sender_tick != 0)
        tr.published_masks[size_t(sender_tick - 1) * shd::full::regions_count + source_roi] = mask;
    return (tag << transport_count_bits) | __popc(mask);
}

__device__ inline unsigned transport_observe(FullTransport tr, unsigned tick, unsigned warp,
                                             unsigned row_lane, unsigned tagged_word) {
#ifdef SHD_CRITICAL
    if (tr.tick_origin >= (1u<<26))
        return tr.observed[(size_t(tick)*shd::full::warps+warp)*transport_slots+row_lane] & transport_count_mask;
#endif
    tr.observed[(size_t(tick) * shd::full::warps + warp) * transport_slots + row_lane] = tagged_word;
    return tagged_word & transport_count_mask;
}

struct TransportEdge {
    int source, slot, word, shift;
};
struct TransportRegion {
    int begin, end, tensor_first, tensor_count, cuda_first, cuda_count;
};
struct TransportMap {
    std::vector<TransportRegion> regions;
    std::vector<TransportEdge> edges;  // matches graph.roi_sources order
};

TransportMap transport_map(const shd::full::Graph& graph, const std::vector<uint32_t>& base_plan);

// Master coefficients start at one. The plan must already contain base_plan.
// Project each receiving row onto a lattice with step 1/SHD_ROUTE_SCALE
// and physical sum <= 34. The one-bit third target remains exactly one.
cudaError_t encode_transport(const TransportRegion* regions, const TransportEdge* edges,
                             const float* master, uint32_t* plan, cudaStream_t stream = nullptr);

// Raw FP32 gain per receiving ROI (null means one); it is rounded to half as
// in the forward pass. The [ticks][regions_count] current adjoint includes loss_scale.
// Both outputs are unscaled. portal_error is overwritten [ticks][998]; edge_grad is added
// into batch accumulators if present. This computes one observed transport hop.
// Receipts from earlier windows affect the edge gradient but their source state
// is detached, so they do not write a portal adjoint in the active tape.
cudaError_t transport_credit(const TransportRegion* regions, const TransportEdge* edges,
                             const uint32_t* plan, FullTransport trace, const float* d_current,
                             const float* gain, int ticks, float loss_scale, float* portal_error,
                             float* edge_grad, cudaStream_t stream = nullptr);

}  // namespace full_shd
