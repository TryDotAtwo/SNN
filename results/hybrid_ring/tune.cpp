// Compare multiple builds in shuffled rounds on the same resident grid.
// Manifest lines contain label,absolute_so,mode[,physical_warps_per_block].
// The block count stays fixed when a row overrides the width. CUDA event times.
#include "../../warp_wave_bench.cuh"
#include <dlfcn.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>

struct Shape { int t,c,e; unsigned limit; };
using Query = warp_bench::MixedConfig (*)(int,int);
using Run = warp_bench::MixedResult (*)(int,int,int,unsigned,uint32_t,int);
template<class F> F symbol(void* lib,const char* name) {
    auto* p = dlsym(lib,name);
    if (!p) throw std::runtime_error(dlerror());
    return reinterpret_cast<F>(p);
}

struct Case {
    std::string label;
    int mode;
    int width, compute_width;
    warp_bench::MixedConfig config;
    int cells;
    Run run;
    std::vector<double> times;
    uint64_t digest = 0;
};
double quantile(const std::vector<double>& sorted,double q) {
    const double i=q*(sorted.size()-1);
    const size_t lo=size_t(i), hi=std::min(lo+1,sorted.size()-1);
    return sorted[lo]+(i-lo)*(sorted[hi]-sorted[lo]);
}

int main(int argc,char** argv) try {
    const bool profile=argc==8 && std::string(argv[7])=="--profile";
    const bool allow_local=argc==8 && std::string(argv[7])=="--include-local";
    if(argc!=7 && !profile && !allow_local)
        throw std::runtime_error("tune manifest.csv W warps ticks rounds seed [--profile|--include-local]");
    const int w=std::stoi(argv[2]), warps=std::stoi(argv[3]), ticks=std::stoi(argv[4]);
    const int rounds=std::stoi(argv[5]);
    const unsigned seed=std::stoul(argv[6]);
    if(w<=0||w>32||warps<=0||warps%w||ticks<=0||rounds<=0) throw std::runtime_error("invalid grid or sample count");
    const int blocks=warps/w;
    if(profile && rounds!=1) throw std::runtime_error("--profile takes exactly one sample");
    std::ifstream manifest(argv[1]);
    if(!manifest) throw std::runtime_error("cannot open manifest");
    std::map<std::string,void*> handles;
    std::vector<Case> cases;
    std::array<int,3> graph{};
    int skipped=0;
    for(std::string line;std::getline(manifest,line);) {
        if(line.empty()||line[0]=='#') continue;
        std::istringstream input(line);
        std::string label,path,mode_text,width_text;
        if(!std::getline(input,label,',')||!std::getline(input,path,',')||!std::getline(input,mode_text,','))
            throw std::runtime_error("invalid manifest row: "+line);
        const int mode=std::stoi(mode_text);
        const int width=std::getline(input,width_text) ? std::stoi(width_text) : w;
        if(width<1 || width>32) throw std::runtime_error("invalid width: "+line);
        if(!handles.count(path)) {
            void* lib=dlopen(path.c_str(),RTLD_NOW|RTLD_LOCAL);
            if(!lib) throw std::runtime_error(dlerror());
            handles.emplace(path,lib);
        }
        void* lib=handles.at(path);
        const auto shape=symbol<Shape(*)()>(lib,"ring_shape")();
        const std::array<int,3> current{shape.t,shape.c,shape.e};
        if(graph[0]&&current!=graph) throw std::runtime_error("graph shape changed");
        graph=current;
        const auto cfg=symbol<Query>(lib,"ring_config")(mode,width);
        if((cfg.local_bytes && !allow_local)||cfg.sms*cfg.blocks_per_sm<blocks) {
            std::cerr<<"skip "<<label<<" mode="<<mode<<" regs="<<cfg.regs<<" local="<<cfg.local_bytes<<" blocks/SM="<<cfg.blocks_per_sm<<"\n";
            ++skipped;
            continue;
        }
        using ComputeWidth = int (*)(int,int);
        const auto query_width=reinterpret_cast<ComputeWidth>(dlsym(lib,"ring_compute_warps"));
        // Libraries predating the relay have only neuron-carrying warps.
        if(!query_width && mode>=12) throw std::runtime_error("missing logical warp count: "+label);
        const int compute_width=query_width ? query_width(mode,width) : width;
        if(compute_width<1 || compute_width>width) throw std::runtime_error("invalid logical warp count: "+label);
        cases.push_back({label,mode,width,compute_width,cfg,128*shape.t+32*shape.c,symbol<Run>(lib,"ring_run"),{}});
    }
    if(cases.empty()) throw std::runtime_error("no resident cases");
    std::vector<size_t> order(cases.size());
    std::iota(order.begin(),order.end(),0);
    std::mt19937 gen(0x534e4e);
    if(!profile) for(auto& c:cases) c.run(c.mode,c.width,blocks,ticks,seed,0);
    std::map<int,uint64_t> reference_by_compute_width;
    for(int round=0;round<rounds;++round) {
        if(!profile) std::shuffle(order.begin(),order.end(),gen);
        for(size_t idx:order) {
            auto& c=cases[idx];
            if(profile) std::cerr<<"profile "<<c.label<<" mode="<<c.mode<<"\n";
            auto s=c.run(c.mode,c.width,blocks,ticks,seed,round==0);
            if(!(s.elapsed_us>0)) throw std::runtime_error("invalid event timing");
            c.times.push_back(s.elapsed_us);
            if(round==0) {
                c.digest=s.digest;
                if(c.mode==0||c.mode==6||c.mode==7) {
                    auto [ref, inserted]=reference_by_compute_width.emplace(c.compute_width,s.digest);
                    if(!inserted && ref->second!=s.digest) throw std::runtime_error("independent state mismatch: "+c.label);
                }
            }
        }
    }
    std::cout<<"build,mode,W,warps,N,ticks,rounds,registers,shared_bytes,local_bytes,capacity,median_step_us,p10_step_us,p90_step_us,T_updates_s,first_digest,kernel_us_samples\n";
    std::cout<<std::fixed<<std::setprecision(6);
    for(const auto& c:cases) {
        auto sorted=c.times;
        std::sort(sorted.begin(),sorted.end());
        double step=quantile(sorted,.5)/ticks;
        auto n=int64_t(blocks)*c.compute_width*c.cells;
        auto cap=int64_t(c.config.sms)*c.config.blocks_per_sm*c.compute_width*c.cells;
        std::cout<<c.label<<','<<c.mode<<','<<c.width<<','<<blocks*c.width<<','<<n<<','<<ticks<<','<<rounds<<','
            <<c.config.regs<<','<<c.config.shared_bytes<<','<<c.config.local_bytes<<','<<cap<<','
            <<step<<','<<quantile(sorted,.1)/ticks<<','<<quantile(sorted,.9)/ticks<<','<<n/step/1e6<<','
            <<std::hex<<c.digest<<std::dec<<',';
        for(size_t i=0;i<c.times.size();++i) std::cout<<(i?"|":"")<<c.times[i];
        std::cout<<'\n';
    }
    std::cerr<<"measured="<<cases.size()<<" skipped="<<skipped<<"\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
