#include "../../training/shd/shd_full_graph.hpp"
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <string>

namespace f = shd::full;

int main(int argc, char** argv) try {
    if (argc != 2) throw std::runtime_error("usage: route_audit CHECKPOINT.f32le | --initial");
    const auto graph = f::make_graph();
    const int regions = f::regions_count;
    const int readout = (10*regions+1)*20;
    const int module_bank = f::warps*(f::tiles_per_warp+f::cuda_groups);
    const int legacy = f::parameters + readout + 2*module_bank;
    const int gain_offset = legacy + 3*regions;
    const int edge_offset = legacy + 4*regions + 140 + 3*f::warps;
    const size_t edges = graph.roi_sources.size();
    std::vector<float> master(edges,1.f), gain(regions,1.f);
    if (std::string(argv[1]) != "--initial") {
        std::ifstream in(argv[1],std::ios::binary|std::ios::ate);
        if (!in || in.tellg() != std::streamoff(sizeof(float)*(edge_offset+edges)))
            throw std::runtime_error("checkpoint size does not match full-adaptive weights.f32le");
        in.seekg(sizeof(float)*gain_offset);
        in.read(reinterpret_cast<char*>(gain.data()),sizeof(float)*regions);
        in.seekg(sizeof(float)*edge_offset);
        in.read(reinterpret_cast<char*>(master.data()),sizeof(float)*edges);
        if(!in) throw std::runtime_error("incomplete checkpoint");
    }
    size_t fp_diff=0, changed=0, fixed=0, room=0, changed_rows=0, gain_diff=0, effective_diff=0;
    std::map<int,int> histogram;
    for(int roi=0;roi<regions;++roi) {
        const int begin=graph.roi_offsets[roi], end=graph.roi_offsets[roi+1], degree=end-begin;
        const int field=roi-graph.warp_roi_offsets[graph.regions[roi].warp];
        if (!(degree>=1 && degree<=34 && field>=0 && field<3)) throw std::runtime_error("invalid graph");
        const bool fixed_third=field==2;
        if(fixed_third) fixed+=degree;
        if(!fixed_third && degree<34) room+=degree;
        std::vector<int> q(degree,1);
        for(int k=begin;k<end;++k) {
            if (!(master[k]>=0.25f && master[k]<=8.f)) throw std::runtime_error("invalid edge master");
            fp_diff+=master[k]!=1.f;
        }
        if(!fixed_third) for(int total=degree;total<34;++total) {
            float improvement=0.5f;
            int best=-1;
            for(int j=0;j<degree;++j){
                const float residual=master[begin+j]-q[j];
                if(residual>improvement){improvement=residual;best=j;}
            }
            if(best<0)break;
            ++q[best];
        }
        if (!(gain[roi]>=0.125f && gain[roi]<=4.f)) throw std::runtime_error("invalid gain");
        int exp=0;
        std::frexp(gain[roi],&exp);
        // All accepted gains lie in the normal binary16 range.
        const float rounded_gain=std::ldexp(std::nearbyint(std::ldexp(gain[roi],11-exp)),exp-11);
        gain_diff+=rounded_gain!=1.f;
        bool row_changed=false;
        for(int x:q){
            changed+=x!=1;row_changed|=x!=1;
            effective_diff+=rounded_gain*x!=1.f;
            ++histogram[x];
        }
        changed_rows+=row_changed;
    }
    std::cout<<"edge_offset_floats="<<edge_offset<<" edges="<<edges<<" physical_plan_coeff_changed="<<changed
        <<" changed_rows="<<changed_rows<<" nonunit_masters="<<fp_diff<<" fixed_third_field="<<fixed
        <<" edges_with_budget_room="<<room<<" rounded_gain_changed_rois="<<gain_diff
        <<" effective_q_times_gain_changed="<<effective_diff<<" histogram";
    for(auto p:histogram) std::cout<<" "<<p.first<<":"<<p.second;
    std::cout<<"\n";
    return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
