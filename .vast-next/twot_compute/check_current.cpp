#include "region_matched.hpp"

#include <array>
#include <cstdio>

int main() {
    const auto graph = region_graph::build_matched();
    constexpr unsigned mask = 1023;
    constexpr unsigned peak_spikes = region_graph::matched_portal_lanes;
    std::array<unsigned, 4> shape{};
    unsigned max_total = 0;
    for (int warp = 0; warp < region_graph::compute_warp_count; ++warp) {
        const int start = graph.warp_roi_start[warp];
        const int regions = graph.warp_roi_start[warp + 1] - start;
        if (regions < 1 || regions > 3) return 1;
        ++shape[regions];
        std::array<unsigned, region_graph::roi_count> membership{};
        for (int roi = 0; roi < regions; ++roi) {
            const auto& neighbors = graph.neighbors[start + roi];
            const unsigned total = neighbors.size() * peak_spikes;
            if (total > mask) return 2;
            if (total > max_total) max_total = total;
            for (int src : neighbors) membership[src] |= 1u << (10 * roi);
        }
        if (regions > 2) continue;
        for (unsigned trial = 0; trial < 64; ++trial) {
            unsigned original = 0, replacement = 0;
            for (unsigned src = 0; src < membership.size(); ++src) {
                const unsigned old = membership[src];
                const unsigned wide = (old & mask) | ((old << 6) & (mask << 16));
                const unsigned n = trial == 0 ? peak_spikes : (src * (1 + trial) + trial * trial) % (peak_spikes + 1);
                original += old * n;
                replacement += wide * n;
            }
            for (int roi = 0; roi < regions; ++roi)
                if (((original >> (10 * roi)) & mask) != ((replacement >> (16 * roi)) & mask)) return 3;
            if (regions == 1 && (replacement >> 16) != 0) return 4;
        }
    }
    std::printf("Warp ROI histogram 1/2/3: %u/%u/%u. Peak current count: %u/%u\n",
                shape[1], shape[2], shape[3], max_total, mask);
}
