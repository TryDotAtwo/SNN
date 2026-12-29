#pragma once

#include <cstddef>
#include <cstdint>

#ifndef HYBRID_CTA_MAILBOX_STRIDE_WORDS
#define HYBRID_CTA_MAILBOX_STRIDE_WORDS 8
#endif
#ifndef HYBRID_CTA_TICK_UNROLL
#define HYBRID_CTA_TICK_UNROLL 1
#endif
#ifndef HYBRID_CTA_RECEIVER_LAST
#define HYBRID_CTA_RECEIVER_LAST 1
#endif
#ifndef HYBRID_CTA_SHARED_EDGE_WORDS
#define HYBRID_CTA_SHARED_EDGE_WORDS 12
#endif
#ifndef HYBRID_RELAY_SHARED_TENSOR_WORDS
#define HYBRID_RELAY_SHARED_TENSOR_WORDS 1
#endif
#ifndef HYBRID_RELAY_SHARED_EDGE_WORDS
#define HYBRID_RELAY_SHARED_EDGE_WORDS 12
#endif
#ifndef HYBRID_RELAY_TICK_UNROLL
#define HYBRID_RELAY_TICK_UNROLL 1
#endif
#ifndef HYBRID_RELAY_RECEIVER_LAST
#define HYBRID_RELAY_RECEIVER_LAST 0
#endif
#ifndef HYBRID_RELAY_FUSE_INBOX
#define HYBRID_RELAY_FUSE_INBOX 1
#endif

namespace hybrid_cta {
static_assert(HYBRID_CTA_TICK_UNROLL == 1 || HYBRID_CTA_TICK_UNROLL == 2);
static_assert(HYBRID_CTA_RECEIVER_LAST == 0 || HYBRID_CTA_RECEIVER_LAST == 1);
static_assert(HYBRID_CTA_SHARED_EDGE_WORDS >= 0);
static_assert(HYBRID_RELAY_SHARED_TENSOR_WORDS >= 0 && HYBRID_RELAY_SHARED_TENSOR_WORDS <= 4);
static_assert(HYBRID_RELAY_SHARED_EDGE_WORDS >= 0);
static_assert(HYBRID_RELAY_TICK_UNROLL == 1 || HYBRID_RELAY_TICK_UNROLL == 2);
static_assert(HYBRID_RELAY_RECEIVER_LAST == 0 || HYBRID_RELAY_RECEIVER_LAST == 1);
static_assert(HYBRID_RELAY_FUSE_INBOX == 0 || HYBRID_RELAY_FUSE_INBOX == 1);
static_assert(HYBRID_CTA_MAILBOX_STRIDE_WORDS > 0, "CTA mailbox stride must be positive");
inline constexpr std::size_t stride_words = HYBRID_CTA_MAILBOX_STRIDE_WORDS;
inline constexpr std::size_t stride_bytes = stride_words * sizeof(std::uint32_t);

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr std::size_t word_offset(std::size_t block) {
    return block * stride_words;
}

constexpr std::size_t allocation_bytes(std::size_t blocks) {
    return blocks * stride_bytes;
}
} // namespace hybrid_cta
