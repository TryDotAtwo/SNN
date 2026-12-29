extern "C" int region_build_plan(uint32_t* out, size_t words) {
    if (out == nullptr || words != plan_words) return 1;
    std::fill_n(out, plan_words, 0u);
    const auto graph = region_graph::build_matched();
    for (int w = 0; w < warps; ++w) {
        uint32_t* dest = out + w * plan_stride;
        const int first = graph.warp_roi_start[w];
        const int end = graph.warp_roi_start[w + 1];
        const int block = w / block_warps;
        const int block_first = graph.block_roi_start[block];
        dest[0] = end - first;
        dest[1] = first;
        dest[2] = block_first;
        std::array<unsigned, roi_count> source_membership{};
        for (int roi = first; roi < end; ++roi) {
            if (graph.neighbors[roi].size() * portal_lanes > current_limit) return 3;
            bool publishes_global = false;
            for (int src : graph.neighbors[roi]) {
                source_membership[src] |= 1u << (current_bits * (roi - first));
                publishes_global |= graph.block[src] != block;
            }
            if (publishes_global) dest[0] |= 1u << (8 + roi - first);
        }
        int lane = 0;
        for (int src = 0; src < roi_count; ++src) if (source_membership[src]) {
            if (lane >= 64) return 2;
            const bool remote = graph.block[src] != block;
            const unsigned idx = remote ? src : src - block_first;
            dest[4 + lane++] = (remote ? remote_flag : 0u) | (idx << route_slot_shift) | source_membership[src];
        }
        dest[3] = (lane + 31) / 32;
    }
    if constexpr (relay_detail::color_mirrors)
        std::copy_n(out, compute_plan_words, out + relay_compute_plan_offset);
    for (int block = 0; block < blocks; ++block) {
        std::array<bool, roi_count> remote{};
        for (int roi = graph.block_roi_start[block]; roi < graph.block_roi_start[block + 1]; ++roi)
            for (const int source : graph.neighbors[roi])
                if (graph.block[source] != block) remote[source] = true;
        auto* const dest = out + compute_plan_words + size_t(block) * relay_plan_stride;
        std::fill_n(dest + 1, relay_detail::source_capacity, relay_detail::empty_source);
        unsigned count = 0;
        for (unsigned source = 0; source < roi_count; ++source) if (remote[source]) {
            if (count == relay_detail::source_capacity) return 4;
            dest[1 + count++] = source;
        }
        dest[0] = (count + 31u) & ~31u;
        if constexpr (relay_detail::color_mirrors) {
            auto* const compute = out + relay_compute_plan_offset + size_t(block) * block_warps * plan_stride;
            if (!mirror_layout::place(compute, dest + 1, count, block)) return 5;
        }
    }
    return 0;
}

