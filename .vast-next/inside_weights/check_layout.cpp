#include <array>
#include <cstdint>
#include <cstdio>

static uint32_t perm(uint32_t a, uint32_t b, unsigned selectors) {
    const uint64_t bytes = (uint64_t(b) << 32) | a;
    uint32_t result = 0;
    for (int i = 0; i < 4; ++i)
        result |= ((bytes >> (8 * ((selectors >> (4 * i)) & 7))) & 255) << (8 * i);
    return result;
}

int main() {
    for (unsigned a = 0; a < 256; ++a)
        for (unsigned b = 0; b < 256; ++b) {
            const unsigned x = (a << 8) | (b << 24);
            const unsigned y = ((b ^ 165) << 8) | ((a ^ 91) << 24);
            const unsigned packed = perm(x, y, 0x7531);
            if (perm(packed, 0, 0x1404) != x || perm(packed, 0, 0x3424) != y) return 1;
        }
    constexpr int tiles = 12, block_threads = 12 * 32;
    for (int n = 0; n <= tiles; n += 2) {
        std::array<bool, 4 * tiles * block_threads> used{};
        for (int t = 0; t < tiles; ++t)
            for (int lane = 0; lane < block_threads; ++lane) {
                int base = t < n ? 4 * (t / 2 * block_threads + lane) + 2 * (t % 2) :
                           2 * n * block_threads + 4 * ((t - n) * block_threads + lane);
                for (int i = 0; i < (t < n ? 2 : 4); ++i) {
                    if (base + i >= (4 * tiles - 2 * n) * block_threads || used[base + i]) return 2;
                    used[base+i] = true;
                }
            }
    }
    std::puts("65536 byte pairs, all 7 packed-prefix lengths, all 384 threads passed");
}
