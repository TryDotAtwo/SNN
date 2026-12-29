use std::io;
use super::replace;
#[path="service_codegen.rs"]
mod service_codegen;

pub fn inject(src:&mut String)->io::Result<()>{
    if let Ok(div)=std::env::var("SHD_PRUNE_TILES"){
        assert!(div=="2" || div=="4");
        let key="const int tile = traversal_tile<Regions, rotate>(step);";
        let code=format!(r#"{key}
                constexpr int divisor={div};
                const int base_tile=(tile/span)*span;
                const int keep=(base_tile+span+divisor-1)/divisor-(base_tile+divisor-1)/divisor;
                if(tile-base_tile>=keep)continue;"#);
        replace(src,key,&code,1)?;
    }
    replace(src,"namespace region_snn_inference {",r#"namespace region_snn_inference {
// Every warp participates once per episode boundary. Different call sites
// for the relay warp and compute warps require the non-aligned PTX form.
__device__ __forceinline__ void episode_boundary(unsigned* boxes,unsigned length) {
    asm volatile("barrier.sync 1, 416;" ::: "memory");
    for(unsigned i=threadIdx.x;i<length;i+=blockDim.x)boxes[i]=0;
    asm volatile("barrier.sync 1, 416;" ::: "memory");
}"#,1)?;
    replace(src,"unsigned event_lo=0, event_hi=0;",r#"unsigned event_lo=0, event_hi=0;
        static_assert(relay_detail::forward_output);
        if(tick && !(tick&31u)){
            if(lane==0) {
                unsigned* flag=mailboxes+max_regions_per_block+region_graph::roi_count+threadIdx.x/32;
                ring_store(static_cast<unsigned>(__cvta_generic_to_shared(flag)),1);
            }
            episode_boundary(mailboxes,relay_mailbox_words);
            #pragma unroll
            for(int i=0;i<Regions;i++)activity[i]=__float2half(0.f);
            #pragma unroll
            for(int m=0;m<tiles;m++){
                spikes[m]={};
                #pragma unroll
                for(int p=0;p<2;p++)voltage[m][p]=__float2half2_rn(0.f);
            }
            packed_extra=0;
            #pragma unroll
            for(int g=0;g<pairs;g++){
                extra_v[g]=__float2half2_rn(0.f);
                if constexpr(!pack_cuda_spikes)extra_spikes[g]=__float2half2_rn(0.f);
            }
        }"#,1)?;
    replace(src,"if (tick >= 8) {","if ((tick&31u) >= 8) {",1)?;
    replace(src,"((tick-8)*gridDim.x","((tick-8-8*(tick>>5))*gridDim.x",1)?;
    replace(src,"relay(sources + 1, sources[0], boxes, mirrors, done, block_sweeps, mailboxes, first, count);",
        r#"for(unsigned t=0;t<ticks;t+=32){
                    relay(sources + 1, sources[0], boxes+(t>>5)*mailbox_word_offset<true>(region_graph::roi_count),
                          mirrors,done,block_sweeps,mailboxes,first,count);
                    if(t+32<ticks)episode_boundary(mailboxes,relay_mailbox_words);
                }"#,1)?;
    if std::env::var_os("SHD_CARRY_STREAM").is_some(){
        replace(src,"if(tick && !(tick&31u)){","if(false){",1)?;
        replace(src,"for(unsigned t=0;t<ticks;t+=32){","for(unsigned t=0;t<32;t+=32){",1)?;
        replace(src,"if(t+32<ticks)episode_boundary(mailboxes,relay_mailbox_words);","",1)?;
    }
    if std::env::var_os("SHD_STATE_BITS").is_some(){
        replace(src,"SpikeTile spikes[tiles] = {};",r#"unsigned last_lo=0,last_hi=0;
    const auto previous_tile=[&](int id){
        SpikeTile s;
        const unsigned a=(id<8?last_lo:last_hi)>>(2*(id&7));
        s.b[0]=(a & 0x10001u)*0x3c00u;
        s.b[1]=((a>>1)&0x10001u)*0x3c00u;
        return s;
    };"#,1)?;
        replace(src,"spikes[m]={};","last_lo=last_hi=0;",1)?;
        replace(src,"spikes[tile].b[p] = pack_half2(fired);","",1)?;
        replace(src,"spikes[next_tile<Regions>(tile)]","previous_tile(next_tile<Regions>(tile))",3)?;
        replace(src,"spikes[traversal_tile<Regions, rotate>(region * span)]","previous_tile(traversal_tile<Regions, rotate>(region * span))",1)?;
        replace(src,"spikes[tile]","previous_tile(tile)",2)?;
        replace(src,"if ((tick&31u) >= 8) {","last_lo=event_lo;last_hi=event_hi; if ((tick&31u) >= 8) {",1)?;
    }
    if std::env::var_os("SHD_ROI_BITS").is_some(){
        if std::env::var_os("SHD_PORTS").is_some(){
            replace(src,r#"const unsigned base=((tick-8-8*(tick>>5))*gridDim.x*block_warps+warp)*64+lane;
            spike_counts[base]=event_lo;
            spike_counts[base+32]=event_hi;"#,r#"const unsigned base=(tick-8-8*(tick>>5))*region_graph::roi_count+first_roi;
            #pragma unroll
            for(int r=0;r<Regions;r++){
                unsigned word=__ballot_sync(0xffffffffu,(event_hi>>(8+r*(6/Regions)))&1u);
                if(lane==r)spike_counts[base+r]=word&0x3fffffffu;
            }"#,1)?;
        }else{
        replace(src,r#"const unsigned base=((tick-8-8*(tick>>5))*gridDim.x*block_warps+warp)*64+lane;
            spike_counts[base]=event_lo;
            spike_counts[base+32]=event_hi;"#,r#"const unsigned j=(2*lane+1)*(30/Regions);
            const unsigned base=(tick-8-8*(tick>>5))*region_graph::roi_count+first_roi;
            unsigned out=0;
            // Tile and CUDA spans are multiples of 32, so the two shuffles
            // serve all regions in this warp.
            unsigned lo=__shfl_sync(0xffffffffu,event_lo,j&31);
            unsigned hi=__shfl_sync(0xffffffffu,event_hi,j&31);
            #pragma unroll
            for(int r=0;r<Regions;r++){
                unsigned cell=j<1536/Regions?j+r*(1536/Regions):
                    j+1536-1536/Regions+r*(384/Regions);
                unsigned bit=((cell>>6)&15)+((cell>>1)&16);
                unsigned picked=__ballot_sync(0xffffffffu,((cell<1024?lo:hi)>>bit)&1u);
                if(lane==r)out=picked;
            }
            if(lane<Regions)spike_counts[base+lane]=out;"#,1)?;
        }
    }
    if std::env::var_os("SHD_EPISODE_INPUT").is_some(){
        replace(src,"half activity[Regions] = {};","half activity[Regions] = {}; unsigned cue=0;",1)?;
        replace(src,"unsigned event_lo=0, event_hi=0;",r#"unsigned event_lo=0, event_hi=0;
        if(!(tick&31u)){
            cue=lane<Regions*8 ? __half_as_ushort(external[(tick+(lane&7))*region_graph::roi_count+first_roi+lane/8]) : 0;
        }"#,1)?;
        replace(src,r#"const half drive = external ? external[size_t(tick) * region_graph::roi_count + first_roi + region]
                                            : __float2half_rn(0.f);"#,r#"const unsigned selected_cue=__shfl_sync(0xffffffffu,cue,region*8+(tick&7));
                const half drive=__ushort_as_half((tick&24u)?0:selected_cue);"#,1)?;
    }
    if std::env::var_os("SHD_SYNC_FIRST").is_some(){
        src.insert_str(0,"#include <cooperative_groups.h>\n");
        replace(src,"unsigned event_lo=0, event_hi=0;",
            "unsigned event_lo=0, event_hi=0; if(!tick)cooperative_groups::this_grid().sync();",1)?;
        replace(src,"for(unsigned t=0;t<ticks;t+=32){",
            "cooperative_groups::this_grid().sync(); for(unsigned t=0;t<ticks;t+=32){",1)?;
    }
    if std::env::var_os("SHD_ALIGNED_START").is_some(){
        replace(src,"if(t+32<ticks)episode_boundary(mailboxes,relay_mailbox_words);",r#"if(t+32<ticks){
                        // Cooperative launch guarantees simultaneous residency.
                        // Only the relay warp coordinates independent example boundaries.
                        unsigned* flags=boxes+(ticks>>5)*mailbox_word_offset<true>(region_graph::roi_count)
                            +(t>>5)*gridDim.x;
                        unsigned lane=threadIdx.x&31;
                        if(!lane)asm volatile("st.release.gpu.global.u32 [%0],1;"::"l"(flags+blockIdx.x):"memory");
                        __syncwarp();
                        for(;;){
                            unsigned ready=1;
                            for(unsigned j=lane;j<gridDim.x;j+=32){
                                unsigned f;
                                asm volatile("ld.acquire.gpu.global.u32 %0,[%1];":"=r"(f):"l"(flags+j):"memory");
                                ready&=f;
                            }
                            if(__all_sync(0xffffffffu,ready))break;
                        }
                        episode_boundary(mailboxes,relay_mailbox_words);
                    }"#,1)?;
    }
    if std::env::var_os("SHD_PREPACK_IO").is_some(){
        replace(src,"const float* slab = weights + size_t(warp) * weight_stride;",
            "const float* slab=weights+size_t(warp)*(weight_stride/2);
             const unsigned* fpairs=reinterpret_cast<const unsigned*>(slab);
             static_assert(weight_stride==6144 && !shared_tensor_bias);",1)?;
        replace(src,"rows[m] = load_rows(slab + m * 256, lane);",r#"const uint4 row=reinterpret_cast<const uint4*>(fpairs)[32*m+lane];
        rows[m]={{row.x,row.y,row.z,row.w}};"#,1)?;
        replace(src,"bias[m].b[p] = pack_half2(__floats2half2_rn(tensor_bias[i], tensor_bias[i + 32]));",
            "bias[m].b[p]=fpairs[(48+2*m+p)*32+lane];",1)?;
        replace(src,"extra_weights<groups>(\n                cuda_weights + (2 * g * inputs + e) * 32 + lane, 2 * g, inputs * 32)",
            "unpack_half2(fpairs[(72+2*g+e)*32+lane])",1)?;
        replace(src,"extra_weights<groups>(cuda_bias + 64 * g + lane, 2 * g, 32)",
            "unpack_half2(fpairs[(84+g)*32+lane])",1)?;
        replace(src,"extra_weights<groups>(return_weights + 64 * g + lane, 2 * g, 32)",
            "unpack_half2(fpairs[(90+g)*32+lane])",1)?;
    }
    if std::env::var_os("SHD_ARCH_STREAM").is_some(){
        if std::env::var_os("SHD_CAPACITY").is_some(){
            assert!(std::env::var_os("SHD_STATE_BITS").is_some());
            replace(src,"// Each warp is a self-contained LIF loop.",r#"__device__ unsigned disabled_bits[warps*64];
extern "C" int capacity_mask(const unsigned* src){
    return cudaMemcpyToSymbol(disabled_bits,src,sizeof(disabled_bits));
}
// Each warp is a self-contained LIF loop."#,1)?;
            replace(src,"last_lo=event_lo;last_hi=event_hi;",r#"// Block outgoing spikes only. Retain the original voltage reset.
            event_lo &= ~disabled_bits[warp*64+lane];
            event_hi &= ~disabled_bits[warp*64+lane+32];
            static_assert(!pack_cuda_spikes && pairs==6);
            #pragma unroll
            for(int g=0;g<pairs;g++)extra_spikes[g]=unpack_half2(((event_hi>>(8+g))&0x10001u)*0x3c00u);
            last_lo=event_lo;last_hi=event_hi;"#,1)?;
        }
        assert!(std::env::var_os("SHD_CARRY_STREAM").is_some());
        let layout=u8::from(std::env::var_os("SHD_ROI_BITS").is_some())
            +2*u8::from(std::env::var_os("SHD_INPUT_STRIPES").is_some());
        src.push_str(&format!("\nextern \"C\" int shd_stream_layout() {{return {layout};}}\n"));
        replace(src,"if ((tick&31u) >= 8) {","{",1)?;
        replace(src,"(tick-8-8*(tick>>5))","tick",1)?;
        if std::env::var_os("SHD_INPUT_STRIPES").is_some(){
            replace(src,"unsigned event_lo=0, event_hi=0;","unsigned event_lo=0, event_hi=0;
                if((tick&31u)==0){
                    #pragma unroll
                    for(int r=0;r<Regions;r++)
                        chunk[r]=__half_as_ushort(external[(first_roi+r)*ticks+tick+lane]);
                }",1)?;
            replace(src,"half activity[Regions] = {};","half activity[Regions] = {};unsigned chunk[Regions]={};",1)?;
            replace(src,r#"const half drive = external ? external[size_t(tick) * region_graph::roi_count + first_roi + region]
                                            : __float2half_rn(0.f);"#,
                "const half drive=__ushort_as_half(__shfl_sync(0xffffffffu,chunk[region],tick&31));",1)?;
        }
    }
    if std::env::var_os("SHD_WIDTH_BENCH").is_some(){
        replace(src,"barrier.sync 1, 416;","barrier.sync 1;",2)?;
        if let Ok(n)=std::env::var("SHD_SUM_WARPS"){
            service_codegen::inject(src,n.parse().unwrap(),std::env::var_os("SHD_IO_WARP").is_some())?;
        }
    }
    if std::env::var_os("SHD_PERSIST").is_some(){
        let start=src.find("if(!(tick&31u)){\n            cue=").unwrap();
        let end=src[start..].find("extra_spikes[g]=__float2half2_rn(0.f);").unwrap()+start;
        let end=end+src[end..].find("\n        }").unwrap()+10;
        src.replace_range(start..end,r#"if(!(tick&31u)){
            auto flags=mailboxes+max_regions_per_block+region_graph::roi_count;
            if(tick && !lane)ring_store(static_cast<unsigned>(__cvta_generic_to_shared(flags+threadIdx.x/32)),1);
            auto input=mast_exchange(external,flags,tick/32,false);
            unsigned roi=first_roi+lane/8,j=(lane&7)/2;
            cue=0;
            if(lane<Regions*8 && !(lane&1) && roi<992)
              cue=__half_as_ushort(__float2half(2.5f*input[4*(roi%4)+j]*((float*)spike_counts)[roi*4+j]));
        }"#);
        replace(src,"boxes+(t>>5)*mailbox_word_offset<true>(region_graph::roi_count)","boxes",1)?;
        replace(src,"if(t+32<ticks)episode_boundary(mailboxes,relay_mailbox_words);","",1)?;
        replace(src,"for(unsigned t=0;t<ticks;t+=32){","for(unsigned t=0;t<ticks;t+=32){mast_exchange(external,mailboxes+max_regions_per_block+region_graph::roi_count,t/32,true);",1)?;
        replace(src,"if(lane==r)spike_counts[base+r]=word&0x3fffffffu;","if(lane==r && (tick&31u)>=30)((MastLink*)external)->bits[tick&1][first_roi+r]=word&0x3fffffffu;",1)?;
    }
    Ok(())
}

