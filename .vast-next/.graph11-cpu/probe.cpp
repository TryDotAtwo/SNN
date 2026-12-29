#include "region_matched.hpp"
#include <chrono>
#include <cstdio>

namespace region_snn {
constexpr int block_warps = region_graph::compute_warps_per_block;
constexpr int blocks = region_graph::block_count;
constexpr int warps = region_graph::compute_warp_count;
constexpr size_t roi_count = region_graph::roi_count;
constexpr unsigned max_regions_per_block = region_graph::max_regions_per_block;
constexpr unsigned portal_lanes = region_graph::matched_portal_lanes;
constexpr unsigned current_bits = 10;
constexpr unsigned current_limit = (1u << current_bits) - 1;
constexpr unsigned route_slot_shift = 2 * current_bits + 1;
constexpr unsigned route_slot_limit = (1u << (31 - route_slot_shift)) - 1;
constexpr unsigned route_multiplier_mask = (1u << route_slot_shift) - 1;
constexpr unsigned remote_flag = 0x80000000u;
constexpr unsigned plan_stride = 68;
namespace relay_detail {
constexpr bool color_mirrors = true;
constexpr unsigned lanes = 32;
constexpr unsigned cached_rows = 4;
constexpr unsigned source_capacity = lanes * cached_rows;
constexpr unsigned mirror_count = source_capacity;
constexpr unsigned source_bits = 10;
constexpr unsigned source_mask = (1u << source_bits) - 1;
constexpr unsigned empty_source = 0xffffffffu;
}
constexpr size_t compute_plan_words = size_t(plan_stride) * warps;
constexpr unsigned relay_plan_stride = 1 + relay_detail::source_capacity;
constexpr size_t relay_compute_plan_offset = compute_plan_words + size_t(relay_plan_stride) * blocks;
constexpr size_t plan_words = relay_compute_plan_offset + compute_plan_words;
}

#include "region_mirror_layout.hpp"

using namespace region_snn;
#include "plan.inc"

static unsigned waves(const std::array<unsigned, 32>& banks) {
    return *std::max_element(banks.begin(), banks.end());
}

int main() {
    using namespace relay_detail;
    const auto start = std::chrono::steady_clock::now();
    std::vector<uint32_t> plan(plan_words);
    if (const int err = region_build_plan(plan.data(), plan.size())) return err;
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    unsigned compute_old = 0, compute_new = 0, relay_old = 0, relay_new = 0;
    unsigned compute_rows = 0, relay_rows = 0;
    unsigned old_three = 0, new_three = 0;
    const auto graph = region_graph::build_matched();
    for (int block = 0; block < blocks; ++block) {
        const auto* relay = plan.data() + compute_plan_words + block * relay_plan_stride;
        std::array<unsigned, mirror_count> roi_at{};
        roi_at.fill(empty_source);
        unsigned previous = 0;
        for (unsigned row = 0; row < relay[0] / lanes; ++row) {
            std::array<unsigned, 32> old_bank{}, new_bank{};
            for (unsigned lane = 0; lane < lanes; ++lane) {
                const unsigned id = relay[1 + row * lanes + lane];
                if (id == empty_source) continue;
                const unsigned roi = id & source_mask, slot = id >> source_bits;
                if (roi < previous || slot >= mirror_count || roi_at[slot] != empty_source) return 7;
                roi_at[slot] = roi;
                previous = roi + 1;
                old_bank[(25 + roi) % 32]++;
                new_bank[(25 + slot) % 32]++;
            }
            relay_old += waves(old_bank);
            relay_new += waves(new_bank);
            relay_rows++;
        }
        for (int w = block * block_warps; w < (block + 1) * block_warps; ++w) {
            const auto* direct = plan.data() + w * plan_stride;
            const auto* colored = direct + relay_compute_plan_offset;
            for (unsigned i = 0; i < 4; ++i) if (direct[i] != colored[i]) return 8;
            std::array<unsigned, roi_count> expected{};
            for (int roi = graph.warp_roi_start[w]; roi < graph.warp_roi_start[w + 1]; ++roi)
                for (const int source : graph.neighbors[roi])
                    expected[source] |= 1u << (current_bits * (roi - graph.warp_roi_start[w]));
            for (unsigned row = 0; row < direct[3]; ++row) {
                std::array<unsigned, 32> old_bank{}, new_bank{};
                for (unsigned lane = 0; lane < lanes; ++lane) {
                    const unsigned original = direct[4 + row * lanes + lane];
                    const unsigned remapped = colored[4 + row * lanes + lane];
                    const unsigned roi = (original >> route_slot_shift) & route_slot_limit;
                    const unsigned slot = (remapped >> route_slot_shift) & route_slot_limit;
                    if (original & remote_flag) {
                        if (!(remapped & remote_flag) || slot >= mirror_count || roi_at[slot] != roi ||
                            (original & route_multiplier_mask) != (remapped & route_multiplier_mask) ||
                            expected[roi] != (original & route_multiplier_mask)) return 9;
                        expected[roi] = 0;
                        old_bank[(25 + roi) % 32]++;
                        new_bank[(25 + slot) % 32]++;
                    } else {
                        if (original != remapped) return 10;
                        if (original) {
                            const unsigned source = direct[2] + slot;
                            if (expected[source] != (original & route_multiplier_mask)) return 11;
                            expected[source] = 0;
                        }
                        if (slot == 0) {
                            if (!original) continue;
                            // Count address zero once, regardless of how many padding lanes use it.
                        }
                        old_bank[slot % 32]++;
                        new_bank[slot % 32]++;
                    }
                }
                // Add address zero to rows with padding unless a real local read already used it.
                const unsigned final_route = direct[4 + (row + 1) * lanes - 1];
                const auto row_begin = direct + 4 + row * lanes;
                if (!final_route && std::none_of(row_begin, row_begin + lanes, [](unsigned route) {
                    return route != 0 && (route & ~route_multiplier_mask) == 0;
                })) {
                    ++old_bank[0];
                    ++new_bank[0];
                }
                compute_old += waves(old_bank);
                compute_new += waves(new_bank);
                old_three += waves(old_bank) >= 3;
                new_three += waves(new_bank) >= 3;
                compute_rows++;
            }
            if (std::any_of(expected.begin(), expected.end(), [](unsigned route) { return route != 0; })) return 12;
        }
    }
    std::printf("validated all 998 ROI source routes in %.3f s; compute %u rows %u->%u wavefronts (>=3 %u->%u); relay %u rows %u->%u wavefronts\n",
                seconds, compute_rows, compute_old, compute_new, old_three,new_three,relay_rows,relay_old,relay_new);
}
