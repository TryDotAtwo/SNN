// Compile with the same -DHYBRID_REGION_* shape flags as the graph exporter.
#include "overlay.hpp"
#include "../../../training/shd/shd_full_graph.hpp"
#include <vector>

int main() {
    using namespace shd::full;
    auto a = region_graph::build_matched();
    const auto graph = make_graph();
    const auto stats = statistics(graph);
    std::vector<int> owner(regions_count,-1);
    int count = 0;
    for (int i=0; i<regions_count; ++i) if (owner[i]<0) {
        std::vector<int> stack{i};
        owner[i]=count;
        while (!stack.empty()) {
            int u=stack.back();
            stack.pop_back();
            for (int v : a.neighbors[u]) if (owner[v]<0) {
                owner[v]=count;
                stack.push_back(v);
            }
        }
        ++count;
    }
    std::cerr << "STRUCTURE components=" << count << " cells=" << neurons
              << " tensor=" << stats.tensor_edges << " cuda=" << stats.cuda_edges
              << " regional=" << stats.regional_edges
              << " total=" << stats.tensor_edges+stats.cuda_edges+stats.regional_edges << "\n";
    std::cout << "roi,block,warp,component,cells,degree\n";
    for (int i=0; i<regions_count; ++i)
        std::cout << i << "," << a.block[i] << "," << a.warp[i] << "," << owner[i]
                  << "," << graph.regions[i].cells << "," << a.neighbors[i].size() << "\n";
    return !std::cout;
}
