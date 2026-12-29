// g++ -std=c++17 -O2 -I/usr/local/cuda/include results/hybrid_ring/graph.cpp -o /tmp/ring-graph
// /tmp/ring-graph > results/hybrid_ring/graph.csv
#include "../../hybrid_add_check.hpp"
#include <array>
#include <string>
#include "global_geometry.hpp"

namespace {
constexpr int T=12, C=14, E=2, tensor_cells=128*T, cells=tensor_cells+32*C;
constexpr float ring_weight=0.5f;
constexpr uint32_t seed=1;

struct Graph {
    std::vector<std::vector<int>> forward, reverse;
    std::array<int,5> edges{};
    explicit Graph(int n) : forward(n),reverse(n) {}
    void add(int src,int dst,float weight,int kind) {
        if (fast_reference::half_round(weight)==0) return;
        forward[src].push_back(dst);
        reverse[dst].push_back(src);
        ++edges[kind];
    }
};

Graph build(int warps,bool ring,uint32_t first_warp_seed=seed) {
    Graph g(warps*cells);
    const auto weights=hybrid_add_weights(T,C,E,warps,first_warp_seed);
    for(int w=0;w<warps;++w) {
        const float* a=weights.data()+size_t(w)*hybrid_reference::weight_stride(T,C,E);
        const float* incoming=a+fast_reference::weight_stride(T,1);
        const float* outgoing=incoming+32*C*E+32*C;
        const int b=w*cells;
        for(int m=0;m<T;++m) for(int r=0;r<16;++r) for(int j=0;j<8;++j) {
            const int dst=b+128*m+fast_reference::device_cell(r,j);
            for(int k=0;k<16;++k) {
                const int src=b+128*((m+1)%T)+fast_reference::device_cell(8*(k/8)+j,k%8);
                g.add(src,dst,a[256*m+16*r+k],0);
            }
        }
        for(int c=0;c<C;++c) for(int lane=0;lane<32;++lane) {
            const int pos=32*c+lane, cuda=b+tensor_cells+pos;
            for(int e=0;e<E;++e) {
                const int slot=2*((c/2+e)%(2*T))+((c%2)^((e/(2*T))%2));
                const int source=b+32*slot+(lane^(e/(4*T)));
                g.add(source,cuda,incoming[(c*E+e)*32+lane],1);
            }
            g.add(cuda,b+pos,outgoing[pos],2);
        }
        if(ring) for(int lane=0;lane<16;++lane) {
            const int prev=((w+warps-1)%warps)*cells, next=((w+1)%warps)*cells;
            g.add(prev+tensor_cells+lane,b+tensor_cells+lane,ring_weight,3);
            g.add(next+tensor_cells+lane,b+tensor_cells+32+lane,ring_weight,4);
        }
    }
    return g;
}

// Kosaraju's algorithm. Explicit stacks avoid dependence on recursion depth.
std::vector<int> scc(const Graph& g) {
    const int n=static_cast<int>(g.forward.size());
    std::vector<bool> seen(n);
    std::vector<int> order,stack,next(n),sizes;
    for(int root=0;root<n;++root) {
        if(seen[root]) continue;
        stack.push_back(root); seen[root]=true;
        while(!stack.empty()) {
            const int u=stack.back();
            if(size_t(next[u])==g.forward[u].size()) {order.push_back(u); stack.pop_back(); continue;}
            const int v=g.forward[u][next[u]++];
            if(!seen[v]) {seen[v]=true;stack.push_back(v);}
        }
    }
    std::fill(seen.begin(),seen.end(),false);
    for(auto it=order.rbegin();it!=order.rend();++it) {
        if(seen[*it]) continue;
        int size=0;
        stack.push_back(*it);seen[*it]=true;
        while(!stack.empty()) {
            const int u=stack.back();stack.pop_back();++size;
            for(int v:g.reverse[u]) if(!seen[v]) {seen[v]=true;stack.push_back(v);}
        }
        sizes.push_back(size);
    }
    std::sort(sizes.begin(),sizes.end(),std::greater<int>());
    return sizes;
}
} // namespace

int main(int argc,char** argv) {
    if (argc==2 && std::string(argv[1])=="geometry")
        return measure_global_geometry(build(12,true).forward,40,tensor_cells,tensor_cells+16,16,96);
    const bool relay=argc==2 && std::string(argv[1])=="relay";
    if (relay || (argc==2 && std::string(argv[1])=="global")) {
        constexpr int blocks=40, portals=16;
        const int w=relay ? 11 : 12;
        int local_arcs=0;
        for (int b=0;b<blocks;++b) {
            // Weights are indexed by compact compute warp, skipping each relay.
            const auto local=build(w,true,seed+b*w);
            const auto sizes=scc(local);
            if (sizes.size()!=1 || sizes[0]!=w*cells) return 2;
            for (int arcs:local.edges) local_arcs+=arcs;
        }
        std::puts("mode,blocks,warps_per_block,seed,neurons,verified_local_sccs,local_arcs,global_arcs,total_arcs,scc_count,largest_scc");
        for (int mode=(relay?12:10);mode<=(relay?12:11);++mode) {
            // Contract each proven SCC. Each low 16-bit source point in the gateway's CUDA0
            // maps to its corresponding upper-half lane in the destination gateway's CUDA0.
            Graph quotient(blocks);
            for (int b=0;b<blocks;++b) for(int lane=0;lane<portals;++lane)
                quotient.add(mode==10?b:(b+blocks-1)%blocks,b,ring_weight,0);
            const auto sizes=scc(quotient);
            const int remote=quotient.edges[0];
            std::printf("%s,%d,%d,%u,%d,%d,%d,%d,%d,%zu,%d\n", relay?"relay_ring":(mode==10?"global_self":"global_ring"),
                        blocks,w,seed,blocks*w*cells,blocks,local_arcs,remote,local_arcs+remote,
                        sizes.size(),sizes.front()*w*cells);
        }
        return 0;
    }
    if(argc!=1) { std::fputs("usage: ring-graph [global|relay|geometry]\n",stderr); return 1; }
    std::puts("mode,T,C,E,seed,warps,neurons,tensor_to_tensor,tensor_to_cuda,cuda_to_tensor,prev_to_cuda0,next_to_cuda1,total_arcs,scc_count,largest_scc,second_largest_scc,largest_fraction");
    for(int w:{1,12}) {
        const auto g=build(w,w>1);
        const auto sizes=scc(g);
        int total=0;for(int e:g.edges) total+=e;
        std::printf("%s,%d,%d,%d,%u,%d,%d",w==1?"isolated_warp":"ring_block",T,C,E,seed,w,w*cells);
        for(int e:g.edges) std::printf(",%d",e);
        std::printf(",%d,%zu,%d,%d,%.6f\n",total,sizes.size(),sizes.front(),sizes.size()>1?sizes[1]:0,
                    double(sizes.front())/double(w*cells));
    }
}
