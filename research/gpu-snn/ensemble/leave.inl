// SPDX-License-Identifier: Apache-2.0
        if constexpr(Paged){
            auto next=j.boxes+(size_t(r)*2+(tick&1))*region_graph::roi_count;
            #pragma unroll
            for(int region=0;region<Regions;++region){
                const int pair=(pairs/Regions)*region;
                unsigned fired=__ballot_sync(full,lane<portal_lanes &&
                                 (pack_half2(extra_spikes[pair])&0xffffu)!=0);
                if(!lane) next[first_roi+region]=fired;
            }
        }
        if(j.message){
            // One signed spike count per local warp and publication, no
            // membrane trace or raster leaves the population.
            unsigned c=__ballot_sync(full,(pack_half2(extra_spikes[0])&0xffffu)!=0);
            unsigned t=__ballot_sync(full,(spikes[0].b[0]&0xffffu)!=0);
            packet+=float(__popc(c&mask)+__popc(t&mask)-__popc(c&~mask)-__popc(t&~mask));
            if((tick+1)%j.emit==0 || tick+1==ticks){
                int slot=tick/j.emit;
                if(!lane) j.message[(size_t(r)*j.slots+slot)*j.w+warp]=packet;
                if(!j.first) packet=0; // optional cumulative endpoint counts
                if constexpr(!Paged){
                    if(j.loop && ((tick+1)%j.interval==0 || tick+1==ticks)){
                        exchange(true);
                        if(warp==0) upper(j,r,slot,control);
                        exchange(true);
                    }
                }
            }
        }
        if constexpr(Paged){
            #pragma unroll
            for(int i=0;i<tiles;++i){
                #pragma unroll
                for(int p=0;p<2;++p){
                    snapshot(4*i+p)=pack_half2(voltage[i][p]);
                    snapshot(4*i+2+p)=spikes[i].b[p];
                }
            }
            #pragma unroll
            for(int i=0;i<pairs;++i){
                snapshot(4*tiles+2*i)=pack_half2(extra_v[i]);
                snapshot(4*tiles+2*i+1)=pack_half2(extra_spikes[i]);
            }
            snapshot(words-2)=__float_as_uint(filtered);
            snapshot(words-1)=__float_as_uint(packet);
        }
