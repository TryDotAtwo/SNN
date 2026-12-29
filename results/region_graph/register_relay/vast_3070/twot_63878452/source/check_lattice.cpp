#include <cuda_fp16.h>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>

static uint16_t bits(__half val) {
    uint16_t raw;
    std::memcpy(&raw, &val, sizeof(raw));
    return raw;
}

static unsigned perm(unsigned a, unsigned b, unsigned selector) {
    const auto x = (uint64_t(b) << 32) | a;
    unsigned result = 0;
    for (int i = 0; i < 4; ++i)
        result |= ((x >> (8 * ((selector >> (4 * i)) & 7))) & 255u) << (8 * i);
    return result;
}

int main() {
    unsigned sums = 0;
    for (int bias = -96; bias <= 128; ++bias) {
        const float shifted = __half2float(__float2half_rn(bias / 64.f - 18.f));
        for (int dot = -128; dot <= 128; ++dot) {
            const unsigned pair = perm(0x4c80 + dot, 0x4c80 - dot, 0x5410);
            const uint16_t low = uint16_t(pair), high = uint16_t(pair >> 16);
            if (low != bits(__float2half_rn(18.f + dot / 64.f)) ||
                high != bits(__float2half_rn(18.f - dot / 64.f))) return 1;
            const float drive = __half2float(__float2half_rn(18.f + dot / 64.f)) + shifted;
            if (bits(__float2half_rn(drive)) != bits(__float2half_rn((bias + dot) / 64.f))) return 2;
            ++sums;
        }
    }
    for (unsigned col_mask = 0; col_mask < 65536; ++col_mask) {
        std::array<int, 16> weights;
        int expected_dot = 0;
        for (int k = 0; k < 16; ++k) {
            weights[k] = int((7u*k + col_mask) % 17) - 8;
            if (col_mask & (1u << k)) expected_dot += weights[k];
        }
        for (int mode = 1; mode <= 2; ++mode) {
            int dot = 0;
            for (int lane_t = 0; lane_t < 4; ++lane_t) {
                std::array<unsigned,2> fragments{};
                for (int i = 0; i < 4; ++i) {
                    const int k = 2 * lane_t + (i & 1) + 8 * (i >> 1);
                    if (col_mask & (1u << k))
                        fragments[i / 2] |= (mode == 1 ? 0x3c00u : 0xffffu) << (16 * (i % 2));
                }
                unsigned b = perm(fragments[0], fragments[1], 0x7531);
                if (mode == 1) b = (b >> 2) & 0x01010101u;
                for (int i = 0; i < 4; ++i) {
                    const int k = 2 * lane_t + (i & 1) + 8 * (i >> 1);
                    dot += int8_t(b >> (8 * i)) * (mode == 1 ? weights[k] : -weights[k]);
                }
            }
            if (dot != expected_dot) return 3;
        }
    }
    std::printf("%u bitwise FP16 bias/dot cases, 65536 complete spike columns in both signed/unsigned encodings passed\n", sums);
}
