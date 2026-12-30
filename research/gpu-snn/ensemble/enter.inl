// SPDX-License-Identifier: Apache-2.0
    constexpr int words = 4*tiles+2*pairs+2;
    auto snapshot = [&](int word) -> unsigned& {
        return j.state[((size_t(r)*j.w+warp)*words+word)*32+lane];
    };
    float filtered=0.f, packet=0.f;
    Neurons control;
    if constexpr(Paged) {
        if(j.step) {
            #pragma unroll
            for(int i=0;i<tiles;++i) {
                #pragma unroll
                for(int p=0;p<2;++p){
                    voltage[i][p]=unpack_half2(snapshot(4*i+p));
                    spikes[i].b[p]=snapshot(4*i+2+p);
                }
            }
            #pragma unroll
            for(int i=0;i<pairs;++i){
                extra_v[i]=unpack_half2(snapshot(4*tiles+2*i));
                extra_spikes[i]=unpack_half2(snapshot(4*tiles+2*i+1));
            }
            filtered=__uint_as_float(snapshot(words-2));
            packet=__uint_as_float(snapshot(words-1));
        }
    }
    const unsigned begin=Paged ? j.step : 0;
    const unsigned end=Paged ? begin+1 : ticks;
    const unsigned mask=j.signs ? j.signs[warp] : 0;
    const unsigned channel=j.assignment ? j.assignment[warp] :
                           (warp / (j.width>0 ? j.width : 1)) & 31u;
    #pragma unroll 1
    for(unsigned tick=begin; tick<end; ++tick) {
        float stimulus=0;
        if(j.input) {
            stimulus=j.input[(size_t(r)*ticks+tick)*32+lane];
            if(j.filters){
                filtered=fmaf(j.filters[warp], filtered-stimulus, stimulus);
                stimulus=filtered;
            }
            if(j.loop && tick>=unsigned(j.interval)){
                const unsigned prior=((tick/j.interval)*j.interval-1)/j.emit;
                const unsigned received=j.commands[size_t(r)*j.slots+prior];
                const unsigned command=j.loop==3 ? j.replay[prior] : received;
                int shift=j.address ? lane : channel;
                const float gate=float((command>>shift)&1u);
                if(j.loop==4) stimulus*=2*gate;
                else stimulus+=float(j.loop!=1)*(2*gate-1)*(1.f-FAST_LIF_LEAK);
            }
        }
        unsigned my_mask[Regions]={};
        unsigned* frame=nullptr;
        if constexpr(Paged) {
            frame=j.boxes+(size_t(r)*2+((tick+1)&1))*region_graph::roi_count;
        } else {
            if(j.width==0) frame=j.boxes+(tick&1)*region_graph::roi_count;
            if(j.width>1) frame=shared+block_threads*tiles*shared_tile_words+(tick&1)*3*j.b;
            #pragma unroll
            for(int region=0;region<Regions;++region){
                const int pair=(pairs/Regions)*region;
                my_mask[region]=__ballot_sync(full,lane<portal_lanes &&
                                (pack_half2(extra_spikes[pair])&0xffffu)!=0);
                if(!lane && j.width!=1) frame[first_roi+region-plan[2]]=my_mask[region];
            }
            if(j.width!=1) exchange(j.width==0);
        }
        auto fetch=[&](unsigned route){
            const unsigned src=route>>route_slot_shift;
            if constexpr(Paged) return (route && tick) ? frame[src] : 0u;
            if(j.width==1){
                unsigned result=0;
                #pragma unroll
                for(int i=0;i<Regions;++i) if(src==first_roi+i) result=my_mask[i];
                return result;
            }
            return route ? frame[src-plan[2]] : 0u;
        };
        unsigned raw_a=fetch(route_a), raw_b=fetch(route_b);
