#pragma once
// Study-only substitution used by BOTH the training graph and the native plan.
// The original generator is called unmodified if no partition is requested.
#define build_matched study_original_matched
#include "region_matched.hpp"
#undef build_matched
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace region_graph {
inline Graph build_matched() {
    auto g = study_original_matched();
    const char* filename = std::getenv("SNN_PARTITION");
    if (!filename) return g;
    std::ifstream f(filename);
    int n;
    if (!(f >> n) || n != roi_count) throw std::runtime_error("partition size");
    for (int i=0; i<n; ++i) {
        auto& a = g.neighbors[i];
        int degree;
        if (!(f >> degree) || degree != int(a.size())) throw std::runtime_error("partition degree");
        auto old = a;
        int prev = -1;
        for (int& j : a) {
            if (!(f >> j) || j <= prev || j >= n || j == i) throw std::runtime_error("partition index");
            prev = j;
        }
        for (int j : old) if (g.block[i] == g.block[j] && !std::binary_search(a.begin(),a.end(),j))
            throw std::runtime_error("lost local edge");
        for (int j : a) if (g.block[i] == g.block[j] && !std::binary_search(old.begin(),old.end(),j))
            throw std::runtime_error("extra local edge");
    }
    for (int i=0; i<n; ++i) for (int j : g.neighbors[i]) {
        const auto& a = g.neighbors[j];
        if (!std::binary_search(a.begin(),a.end(),i)) throw std::runtime_error("asymmetric edge");
    }
    if (!(f >> std::ws).eof()) throw std::runtime_error("trailing input");
    return g;
}
} // namespace region_graph

#ifdef STUDY_EXPORT
int main() {
    using namespace region_graph;
    const auto g = build_matched();
    for (int i=0; i<roi_count; ++i) {
        std::cout << i << " " << g.block[i] << " " << g.warp[i] << " " << g.neighbors[i].size();
        for (int j : g.neighbors[i]) std::cout << " " << j;
        std::cout << "\n";
    }
    return !std::cout;
}
#endif
