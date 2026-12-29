#pragma once

#include <cmath>

namespace region_snn::mirror_layout {

inline constexpr unsigned banks = 32;
inline constexpr unsigned slots_per_bank = relay_detail::source_capacity / banks;

struct LoadRow {
    std::array<unsigned, banks> counts{};
    unsigned maximum = 0;
    unsigned at_maximum = 0;
    int weight = 1;

    void refresh() {
        maximum = *std::max_element(counts.begin(), counts.end());
        at_maximum = std::count(counts.begin(), counts.end(), maximum);
    }

    int move_cost(unsigned from, unsigned to) const {
        const unsigned removed = counts[from] - 1;
        const unsigned added = counts[to] + 1;
        const int max_delta = int(added > maximum) -
                              int(removed + 1 == maximum && at_maximum == 1 && added < maximum);
        return weight * (30 * max_delta + int(added) - int(removed) - 1);
    }
};

// Color remote mailboxes for the compute read rows and relay store rows.
// Leave local slots and the relay's global reads in their original order.
inline bool place(uint32_t* compute, uint32_t* sources, unsigned count, int block) {
    using namespace relay_detail;
    if (count == 0) return true;

    std::array<unsigned, region_graph::roi_count> index{};
    for (unsigned i = 0; i < count; ++i) index[sources[i]] = i;
    std::array<std::vector<unsigned>, source_capacity> memberships;
    std::vector<LoadRow> rows;
    rows.reserve(2 * block_warps + cached_rows);
    for (int warp = 0; warp < block_warps; ++warp) {
        const auto* plan = compute + warp * plan_stride;
        for (unsigned batch = 0; batch < plan[3]; ++batch) {
            const unsigned row = rows.size();
            auto& shape = rows.emplace_back();
            shape.weight = 4;
            const auto* routes = plan + 4 + batch * lanes;
            for (unsigned lane = 0; lane < lanes; ++lane) {
                const unsigned route = routes[lane];
                const unsigned slot = (route >> route_slot_shift) & route_slot_limit;
                if (route & remote_flag) memberships[index[slot]].push_back(row);
                else shape.counts[slot % banks] = 1; // Padding lanes broadcast local slot zero.
            }
        }
    }
    for (unsigned first = 0; first < count; first += lanes) {
        const unsigned row = rows.size();
        rows.emplace_back();
        for (unsigned i = first; i < std::min(first + lanes, count); ++i)
            memberships[i].push_back(row);
    }

    std::array<unsigned, source_capacity> color{}, best{};
    std::array<unsigned, banks> used{};
    for (unsigned i = 0; i < count; ++i) {
        color[i] = (max_regions_per_block + i) % banks;
        ++used[color[i]];
        for (const unsigned row : memberships[i]) ++rows[row].counts[color[i]];
    }
    for (auto& row : rows) row.refresh();
    best = color;

    // Balancing by adjacent memory addresses is a feasible starting point.
    // Deterministic annealing can remove conflicts without exceeding four slots per bank.
    uint32_t seed = 1409 + block;
    const auto sample = [&] {
        seed = seed * 1664525u + 1013904223u;
        return double(seed) / 4294967296.0;
    };
    constexpr int passes = 150;
    int cost = 0, best_cost = 0;
    for (int pass = 0; pass < passes; ++pass) {
        const double temperature = 25.0 * (passes - pass) / passes;
        for (unsigned attempt = 0; attempt < count; ++attempt) {
            const unsigned source = unsigned(sample() * count);
            const unsigned from = color[source];
            unsigned to = banks;
            int best_delta = 0;
            for (unsigned bank = 0; bank < banks; ++bank) {
                if (bank == from || used[bank] == slots_per_bank) continue;
                int delta = 0;
                for (const unsigned row : memberships[source]) delta += rows[row].move_cost(from, bank);
                if (to == banks || delta < best_delta || (delta == best_delta && sample() < 0.5)) {
                    to = bank;
                    best_delta = delta;
                }
            }
            if (to == banks || (best_delta > 0 && sample() > std::exp(-best_delta / temperature))) continue;
            color[source] = to;
            --used[from];
            ++used[to];
            for (const unsigned row : memberships[source]) {
                --rows[row].counts[from];
                ++rows[row].counts[to];
                rows[row].refresh();
            }
            cost += best_delta;
            if (cost < best_cost) {
                best_cost = cost;
                best = color;
            }
        }
    }

    used.fill(0);
    std::array<unsigned, region_graph::roi_count> slot_of{};
    for (unsigned i = 0; i < count; ++i) {
        const unsigned bank = best[i];
        const unsigned slot = (banks + bank - max_regions_per_block) % banks + banks * used[bank]++;
        if (slot >= mirror_count) return false;
        const unsigned source = sources[i];
        slot_of[source] = slot;
        sources[i] = (slot << source_bits) | source;
    }
    for (int warp = 0; warp < block_warps; ++warp) {
        auto* const plan = compute + warp * plan_stride;
        auto* const routes = plan + 4;
        for (unsigned lane = 0; lane < lanes * plan[3]; ++lane) {
            const unsigned route = routes[lane];
            if (route & remote_flag) {
                const unsigned source = (route >> route_slot_shift) & route_slot_limit;
                routes[lane] = (route & (remote_flag | route_multiplier_mask)) |
                               (slot_of[source] << route_slot_shift);
            }
        }
    }
    return true;
}

} // namespace region_snn::mirror_layout
