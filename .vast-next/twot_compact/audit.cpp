#include "region_matched.hpp"
#include <cstdio>

namespace region_snn {
constexpr int block_warps = region_graph::compute_warps_per_block;
constexpr int blocks = region_graph::compute_block_count;
constexpr int warps = region_graph::compute_warp_count;
constexpr size_t roi_count = region_graph::roi_count;
constexpr unsigned portal_lanes = region_graph::matched_portal_lanes;
constexpr unsigned current_bits = 10;
constexpr unsigned current_limit = (1u << current_bits) - 1;
constexpr unsigned route_slot_shift = 2 * current_bits + 1;
constexpr unsigned remote_flag = 0x80000000u;
constexpr unsigned plan_stride = 68;
constexpr unsigned max_regions_per_block = region_graph::max_regions_per_block;
constexpr unsigned route_slot_limit = (1u << (31 - route_slot_shift)) - 1;
constexpr unsigned route_multiplier_mask = (1u << route_slot_shift) - 1;
namespace relay_detail {
constexpr unsigned lanes = 32;
constexpr unsigned source_capacity = 128;
constexpr unsigned empty_source = 0xffffffffu;
}
constexpr size_t compute_plan_words = size_t(plan_stride) * warps;
constexpr unsigned relay_plan_stride = 1 + relay_detail::source_capacity;
constexpr size_t plan_words = compute_plan_words + size_t(relay_plan_stride) * blocks;
}

using namespace region_snn;
#include "plan.inc"
#include "bank_plan.hpp"
#include <set>
#include <map>

int main() {
    std::vector<uint32_t> canonical(plan_words);
    if (region_build_plan(canonical.data(), plan_words)) return 1;
    auto lowered = canonical;
    bank_plan::compact(lowered);
    unsigned before = 0, after = 0, loads = 0, worst_before = 0, worst_after = 0;
    for (int w = 0; w < warps; ++w) {
        const int b = w / block_warps;
        std::array<std::map<int, unsigned>, 2> edges;
        for (int mode = 0; mode < 2; ++mode) {
            const auto& plan = mode ? lowered : canonical;
            const auto* h = plan.data() + w * plan_stride;
            const auto* src = plan.data() + compute_plan_words + b * relay_plan_stride + 1;
            for (unsigned r = 0; r < h[3]; ++r) {
                std::array<std::set<int>,32> banks;
                for (int lane = 0; lane < 32; ++lane) {
                    unsigned word = h[4 + r * 32 + lane];
                    const int slot = (word >> route_slot_shift) & route_slot_limit;
                    const bool remote = word & remote_flag;
                    const int physical = remote ? slot + max_regions_per_block : slot;
                    banks[physical % 32].insert(physical);
                    if (word & route_multiplier_mask) {
                        const int roi = remote ? (mode ? src[slot] : slot) : h[2] + slot;
                        if (!edges[mode].emplace(roi,word & route_multiplier_mask).second) return 2;
                    }
                }
                unsigned peak = 0;
                for (const auto& bank : banks) peak = std::max(peak, unsigned(bank.size()));
                if (mode) { after += peak; worst_after = std::max(worst_after, peak); }
                else { before += peak; worst_before = std::max(worst_before, peak); ++loads; }
            }
        }
        if (edges[0] != edges[1]) return 3;
    }
    std::printf("verified_warps=%d warp_lds=%u before_transactions=%u after_transactions=%u worst_before=%u worst_after=%u\n",
                warps,loads,before,after,worst_before,worst_after);
}


