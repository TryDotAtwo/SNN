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

int main() {
    using namespace relay_detail;
    std::vector<uint32_t> plan(plan_words);
    if (const int err = region_build_plan(plan.data(), plan.size())) {
        std::fprintf(stderr, "unable to build production plan, rc=%d\n", err);
        return err;
    }
    const auto graph = region_graph::build_matched();
    auto original = region_graph::build();
    region_graph::matched_detail::add_shortcuts(original);
    region_graph::matched_detail::place_by_closeness(original);
    region_graph::matched_detail::fit_communities(original);
    if (graph.neighbors != original.neighbors || graph.community != original.community) return 6;
    unsigned local = 0, remote = 0, max_remote_sources = 0, max_roi = 0;
    for (int b = 0; b < blocks; ++b) {
        const unsigned count = graph.block_roi_start[b + 1] - graph.block_roi_start[b];
        max_roi = std::max(max_roi,count);
        const auto* relay = plan.data() + compute_plan_words + b * relay_plan_stride;
        unsigned unique = 0;
        for (unsigned i = 0; i < source_capacity; ++i) unique += relay[1 + i] != empty_source;
        max_remote_sources = std::max(max_remote_sources, unique);
    }
    for (int u = 0; u < roi_count; ++u)
        for (const int v : graph.neighbors[u])
            (graph.block[u] == graph.block[v] ? local : remote)++;
    std::array<unsigned, 4> warp_counts{};
    unsigned max_count = 0, max_single = 0, max_two = 0;
    for (int w = 0; w < warps; ++w) {
        const auto* p = plan.data() + w * plan_stride;
        const unsigned count = p[0] & 0xffu;
        if (!count || count > 3) return 7;
        ++warp_counts[count];
        max_two = std::max(max_two, p[3]);
        unsigned routes = 0;
        for (unsigned i = 0; i < 64; ++i) routes += p[4 + i] != 0;
        max_count = std::max(max_count, routes);
        if (count == 1) max_single = std::max(max_single, routes);
    }
    std::printf("blocks=%d warps_per_block=%d plan_words=%zu ROI=%zu within=%u cross=%u max_local_ROI=%u max_remote_sources=%u singleton=%u pairs=%u triple=%u max_routes=%u max_singleton_routes=%u max_rows=%u\n",
                blocks,block_warps,plan_words,roi_count,local,remote,max_roi,max_remote_sources,
                warp_counts[1],warp_counts[2],warp_counts[3],max_count,max_single,max_two);
}
