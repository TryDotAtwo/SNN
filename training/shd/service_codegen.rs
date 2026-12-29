use super::replace;
use std::io;
pub fn inject(src:&mut String,n:usize,io_warp:bool)->io::Result<()> {
    assert!((1..=3).contains(&n) && n+io_warp as usize<=3);
    let defs=format!("constexpr int svc_sum={n}; constexpr bool svc_io={io_warp};\n");
    replace(src,"// Each warp is a self-contained LIF loop.",&(defs+include_str!("warp_service.cuh")+"\n// Each warp is a self-contained LIF loop."),1)?;
    let bytes="constexpr size_t relay_shared_bytes = sizeof(unsigned) * (shared_parameter_words + relay_mailbox_words);";
    replace(src,bytes,"",1)?;
    replace(src,"// Each warp is a self-contained LIF loop.","constexpr size_t relay_shared_bytes=4*(shared_parameter_words+svc_words); //",1)?;
    replace(src,"episode_boundary(mailboxes,relay_mailbox_words);","episode_boundary(mailboxes,svc_slots);",2)?;
    replace(src,"slot < relay_mailbox_words;","slot < svc_slots;",1)?;
    replace(src,"if (local_warp == block_warps) {",r#"if(local_warp>block_warps){
        if(local_warp<=block_warps+svc_sum)aggregate(local_warp-block_warps-1,plans,mailboxes,done,ticks);
        else if constexpr(svc_io)service_io(external,spike_counts,mailboxes,io_first,io_count,ticks);
        return;
    }
    if (local_warp == block_warps) {"#,1)?;
    replace(src,"    __syncthreads();",r#"    const unsigned io_first=plans[blockIdx.x*block_warps*plan_stride+2];
    const unsigned io_count=(blockIdx.x+1==blocks?region_graph::roi_count:
        plans[(blockIdx.x+1)*block_warps*plan_stride+2])-io_first;
    if constexpr(svc_io){
        unsigned l=threadIdx.x&31;
        if(threadIdx.x/32==block_warps+svc_sum+1 && l<io_count){
            #pragma unroll
            for(int k=0;k<8;k++)mailboxes[svc_slots+k*max_regions_per_block+l]=
                __half_as_ushort(external[k*region_graph::roi_count+io_first+l]);
        }
    }
    __syncthreads();"#,1)?;
    replace(src,"*block_sweeps = 0;\n            }\n            return;",r#"*block_sweeps = 0;
            }
            if constexpr(svc_io)asm volatile("barrier.sync 2;":::"memory");
            return;"#,1)?;
    replace(src,"fast_warp::ring_store(address, 1);\n        }",r#"fast_warp::ring_store(address, 1);
        }
        if constexpr(svc_io)asm volatile("barrier.sync 2;":::"memory");"#,1)?;
    replace(src,"raw_a = read_mirror(mirror_a);","",1)?;
    replace(src,"if constexpr (SecondRow) raw_b = read_mirror(mirror_b);","",1)?;
    replace(src,"for (unsigned tick = 0; tick < ticks; ++tick) {",r#"
#ifdef SHD_SERVICE_STATS
    unsigned fresh=0,empty=0,prior=0;
#endif
    for (unsigned tick = 0; tick < ticks; ++tick) {"#,1)?;
    replace(src,"const unsigned packed_current = !Relay && period == 0 ? 0 : __reduce_add_sync(0xffffffffu,\n            multiplier_a * spikes_a + multiplier_b * spikes_b);",r#"const auto incoming_sum=read_sum(mailboxes,threadIdx.x/32);
        const unsigned packed_current=unsigned(incoming_sum);
#ifdef SHD_SERVICE_STATS
        unsigned seq=unsigned(incoming_sum>>48);
        if(!(tick&31))prior=0;
        fresh+=seq!=prior && seq!=0; empty+=!seq; prior=seq;
        if(tick+1==ticks && !lane)arrivals[warp]=make_uint2(fresh,empty);
#endif"#,1)?;
    replace(src,"const unsigned count = !Relay && period == 0 ? 0 : __reduce_add_sync(0xffffffffu,\n                    ((route_a >> 20) & 1u) * spikes_a + ((route_b >> 20) & 1u) * spikes_b);","const unsigned count=unsigned(incoming_sum>>32)&65535u;",1)?;
    if io_warp {
        replace(src,"cue=lane<Regions*8 ? __half_as_ushort(external[(tick+(lane&7))*region_graph::roi_count+first_roi+lane/8]) : 0;","",1)?;
        replace(src,"if (Relay || period != 0 || clique) {","if(!(tick&31u))cue=lane<Regions*8 ? mailboxes[svc_slots+(lane&7)*max_regions_per_block+first_slot+lane/8] : 0;\n        if (Relay || period != 0 || clique) {",1)?;
        replace(src,"if(lane<Regions)spike_counts[base+lane]=out;","if(lane<Regions)mailboxes[io_output+((tick&31)-8)*max_regions_per_block+first_slot+lane]=out;",1)?;
    }
    Ok(())
}
