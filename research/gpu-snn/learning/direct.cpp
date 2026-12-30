// C++17. direct.py exports the fitted LUT and compiles this file.
// Only a raw packet pointer reaches predict(). No labels or row metadata.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>
#if defined(__SSE2__)
#include <immintrin.h>
#endif
#include "direct_fit.hpp"

using Clock = std::chrono::steady_clock;
using Byte = std::uint8_t;
constexpr std::size_t stride = frames * channels;
constexpr std::size_t words = (channels + 31) / 32;
using Mask = std::array<std::uint32_t, words>;
struct History { Mask seen, high; };

struct Levels { std::uint32_t active, high; };

// Extract bit planes from a single frame. Never load into the next frame.
static inline Levels levels(const Byte* p, std::size_t n) {
#if defined(__AVX2__)
    if (n == 32) {
        const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        const auto zero = _mm256_cmpeq_epi8(v, _mm256_setzero_si256());
        const auto hi = _mm256_cmpeq_epi8(v, _mm256_set1_epi8(char(high_level)));
        return {~std::uint32_t(_mm256_movemask_epi8(zero)),
                std::uint32_t(_mm256_movemask_epi8(hi))};
    }
#endif
#if defined(__SSE2__)
    if (n <= 16) {
        alignas(16) Byte tail[16] = {};
        std::memcpy(tail, p, n);
        const auto v = _mm_load_si128(reinterpret_cast<const __m128i*>(tail));
        const auto zero = _mm_cmpeq_epi8(v, _mm_setzero_si128());
        const auto hi = _mm_cmpeq_epi8(v, _mm_set1_epi8(char(high_level)));
        return {std::uint32_t(_mm_movemask_epi8(zero)) ^ 65535u,
                std::uint32_t(_mm_movemask_epi8(hi))};
    }
    const Levels a = levels(p, 16), b = levels(p + 16, n - 16);
    return {a.active | (b.active << 16), a.high | (b.high << 16)};
#else
    Levels result{};
    for (std::size_t j = 0; j < n; ++j) {
        result.active |= std::uint32_t(p[j] != 0) << j;
        result.high |= std::uint32_t(p[j] == high_level) << j;
    }
    return result;
#endif
}

static inline void write_frame(History& state, const Byte* frame) {
    for (std::size_t i = 0; i < words; ++i) {
        const auto m = levels(frame + 32*i, std::min<std::size_t>(32, channels - 32*i));
        state.high[i] |= m.high & ~state.seen[i];
        state.seen[i] |= m.active;
    }
}

static inline int answer(const History& state, const Byte* frame) {
    // Query-local scalars only. Nothing here persists between frames.
    static_assert(channels <= std::numeric_limits<std::int32_t>::max());
    std::int32_t sum = 0;
    bool any = false;
    for (std::size_t i = 0; i < words; ++i) {
        const auto m = levels(frame + 32*i, std::min<std::size_t>(32, channels - 32*i));
        for (auto bits = m.active; bits; bits &= bits - 1) {
            any = true;
            const unsigned bit = __builtin_ctz(bits);
            const std::size_t key = 32*i + bit;
            const auto src = source_port[key];
            if (!((state.seen[src / 32] >> (src % 32)) & 1u))
                throw std::runtime_error("unwritten address");
            const unsigned a = (state.high[src / 32] >> (src % 32)) & 1u;
            const unsigned b = (m.high >> bit) & 1u;
            const unsigned flip = (invert[key / 8] >> (key % 8)) & 1u;
            sum += (a ^ b ^ flip) ? 1 : -1;
        }
    }
    if (!any) throw std::runtime_error("missing query");
    return int(sum > 0);
}

static inline int predict(const Byte* packet) {
    History state{};
    // The public format guarantees two consecutive write phases, each as
    // long as the corresponding query phase, entirely before query onset.
    // No restriction on relative start times across the channels.
    for (std::size_t t = 0; t <= last_start; ++t)
        write_frame(state, packet + t * channels);
    // All remaining write frames repeat or complement an already seen level.
    // The query's first frame identifies all requested ports and their B values.
    asm volatile("" : : "m"(state) : "memory");
    return answer(state, packet + onset * channels);
}

struct Result { int pred; std::int64_t ns; };

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::runtime_error("usage: direct test.u8 direct-test.csv");
        std::ifstream input(argv[1], std::ios::binary | std::ios::ate);
        const std::streamoff bytes = input.tellg();
        if (bytes <= 0 || std::uintmax_t(bytes) % stride ||
            std::uintmax_t(bytes) > std::numeric_limits<std::size_t>::max())
            throw std::runtime_error("invalid packet extent");
        std::vector<Byte> ram(static_cast<std::size_t>(bytes));
        input.seekg(0);
        if (!input.read(reinterpret_cast<char*>(ram.data()), bytes))
            throw std::runtime_error("incomplete packet file");
        const std::size_t n = ram.size() / stride;
        std::vector<Result> output(n);
        std::vector<std::size_t> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::mt19937 rng(1); // Presentation order only, matching explicit.cpp.
        std::shuffle(order.begin(), order.end(), rng);
        for (auto j : order) {
            const Byte* packet = ram.data() + stride*j;
            const auto start = Clock::now();
            asm volatile("" : : "r"(packet) : "memory");
            output[j].pred = predict(packet);
            asm volatile("" : : "m"(output[j].pred) : "memory");
            const auto end = Clock::now();
            output[j].ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                               end - start).count();
        }
        std::ofstream out(argv[2]);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out << "row,pred,time_ns,score0,score1\n";
        for (std::size_t j = 0; j < n; ++j) {
            const auto& r = output[j];
            // Signed class indicators only, not calibrated logits.
            out << j << ',' << r.pred << ',' << r.ns
                << (r.pred ? ",-1,1\n" : ",1,-1\n");
        }
        out.close();
        // State and trained array payloads only. Frame-format constants,
        // timing harness, executable and transient scalar registers excluded.
        // Preserve the four-field stdout interface used by direct.py.
        // These are scalar payload sizes, not a physical register count.
        std::cerr << "query_sum_bytes=" << sizeof(std::int32_t)
                  << " query_present_bytes=" << sizeof(bool)
                  << " query_count_bytes=0\n";
        std::cout << sizeof(History) << ' ' << sizeof(source_port) << ' '
                  << sizeof(invert) << ' ' << sizeof(high_level) << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
