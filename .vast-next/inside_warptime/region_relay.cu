#include "region_graph.hpp"

#ifndef HYBRID_REGION_SHARED_EDGE_WORDS
#if HYBRID_REGION_COMPUTE_WARPS <= 11
#define HYBRID_REGION_SHARED_EDGE_WORDS 0
#else
#define HYBRID_REGION_SHARED_EDGE_WORDS 14
#endif
#endif
#ifndef HYBRID_REGION_SHARED_TENSOR_WORDS
#if HYBRID_REGION_COMPUTE_WARPS <= 11
#define HYBRID_REGION_SHARED_TENSOR_WORDS 0
#else
#define HYBRID_REGION_SHARED_TENSOR_WORDS 4
#endif
#endif
#ifndef HYBRID_REGION_MMA_BEFORE_RECEIVE
#if HYBRID_REGION_COMPUTE_WARPS <= 11
#define HYBRID_REGION_MMA_BEFORE_RECEIVE 2
#else
#define HYBRID_REGION_MMA_BEFORE_RECEIVE 3
#endif
#endif
#if HYBRID_REGION_COMPUTE_WARPS <= 11
#ifndef HYBRID_REGION_TICK_UNROLL
#if HYBRID_REGION_RESIDENT_CTAS == 46
#define HYBRID_REGION_TICK_UNROLL 4
#else
#define HYBRID_REGION_TICK_UNROLL 6
#endif
#endif
#ifndef HYBRID_REGION_SHARED_TENSOR_BIAS
#define HYBRID_REGION_SHARED_TENSOR_BIAS 1
#endif
#ifndef HYBRID_REGION_RELAY_FORWARD_OUTPUT
#define HYBRID_REGION_RELAY_FORWARD_OUTPUT 1
#endif
#endif
#include "region_snn_device.cuh"

extern "C" const void* region_relay_kernel(bool trace) {
    return trace ? reinterpret_cast<const void*>(region_snn::kernel<true, true>)
                 : reinterpret_cast<const void*>(region_snn::kernel<false, true>);
}

extern "C" std::size_t region_relay_shared_bytes() {
    return region_snn::relay_shared_bytes;
}

extern "C" const void* region_relay_clock_kernel() {
    return reinterpret_cast<const void*>(region_snn::kernel<false, true, true>);
}

