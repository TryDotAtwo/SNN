#pragma once
#include <array>
#include <algorithm>
#include <vector>
#include <stdexcept>

namespace bank_plan {
using namespace region_snn;
constexpr int lanes = 32;
constexpr int capacity = relay_detail::source_capacity;

// Distinct addresses sharing a bank serialize. Lanes may repeat one address
// for padding, which broadcasts it without another bank transaction.
inline void compact(std::vector<uint32_t>& plan) {
    for (int b = 0; b < blocks; ++b) {
        auto* relay = plan.data() + compute_plan_words + b * relay_plan_stride;
        auto* src = relay + 1;
        std::array<int, region_graph::roi_count> slot;
        slot.fill(-1);
        for (int p = 0; p < capacity; ++p)
            if (src[p] != relay_detail::empty_source) slot.at(src[p]) = p;
        std::array<std::array<int, lanes>, block_warps> hits{};
        std::array<std::array<bool, block_warps>, capacity> consumers{};
        auto* first = plan.data() + b * block_warps * plan_stride;
        for (int w = 0; w < block_warps; ++w) {
            auto* routes = first + w * plan_stride + 4;
            for (int i = 0; i < 64; ++i) {
                const unsigned word = routes[i];
                if (!(word & route_multiplier_mask)) continue;
                const int idx = (word >> route_slot_shift) & route_slot_limit;
                if (word & remote_flag) {
                    const int p = slot.at(idx);
                    if (p < 0) throw std::logic_error("remote source missing from relay list");
                    consumers[p][w] = true;
                    ++hits[w][(max_regions_per_block + p) % lanes];
                } else {
                    ++hits[w][idx % lanes];
                }
            }
        }
        // All 32 global addresses touched by a relay load remain the same.
        for (int pass = 0; pass < 5; ++pass) {
            bool improved = false;
            for (int p = 0; p < capacity; ++p)
                for (int q = p + 1; q / lanes == p / lanes; ++q) {
                    const int a = (max_regions_per_block + p) % lanes;
                    const int z = (max_regions_per_block + q) % lanes;
                    int delta = 0;
                    for (int w = 0; w < block_warps; ++w) {
                        const int move = int(consumers[p][w]) - int(consumers[q][w]);
                        delta += move * (hits[w][z] - hits[w][a]) + move * move;
                    }
                    if (delta >= 0) continue;
                    for (int w = 0; w < block_warps; ++w) {
                        const int move = int(consumers[p][w]) - int(consumers[q][w]);
                        hits[w][a] -= move;
                        hits[w][z] += move;
                    }
                    std::swap(src[p], src[q]);
                    std::swap(consumers[p], consumers[q]);
                    improved = true;
                }
            if (!improved) break;
        }
        for (int p = 0; p < capacity; ++p)
            if (src[p] != relay_detail::empty_source) slot[src[p]] = p;
        for (int w = 0; w < block_warps; ++w) {
            auto* header = first + w * plan_stride;
            auto* routes = header + 4;
            std::array<std::vector<unsigned>, lanes> banks;
            for (int i = 0; i < 64; ++i) {
                unsigned word = routes[i];
                if (!(word & route_multiplier_mask)) continue;
                int idx = (word >> route_slot_shift) & route_slot_limit;
                if (word & remote_flag) {
                    idx = slot.at(idx);
                    word = (word & (remote_flag | route_multiplier_mask)) |
                           (unsigned(idx) << route_slot_shift);
                    idx += max_regions_per_block;
                }
                banks[idx % lanes].push_back(word);
            }
            std::array<std::vector<unsigned>, 2> rows;
            const int nrows = header[3] == 2 ? 2 : 1;
            for (const auto& bank : banks) {
                int r = rows[0].size() <= rows[1].size() ? 0 : 1;
                for (unsigned word : bank) {
                    rows[nrows == 2 ? r : 0].push_back(word);
                    r ^= 1;
                }
            }
            for (int r = 0; r < nrows; ++r) {
                if (rows[r].size() > lanes) throw std::logic_error("oversized route row");
                const unsigned pad = rows[r].empty() ? 0 : rows[r][0] & ~route_multiplier_mask;
                std::fill_n(routes + r * lanes, lanes, pad);
                std::copy(rows[r].begin(), rows[r].end(), routes + r * lanes);
            }
            if (nrows == 1) std::fill_n(routes + lanes, lanes, 0u);
        }
    }
}
} // namespace bank_plan
