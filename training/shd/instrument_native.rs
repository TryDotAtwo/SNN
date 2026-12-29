use std::{env, fs, io, path::PathBuf};

fn replace(source: &mut String, before: &str, after: &str, occurrences: usize) -> io::Result<()> {
    if source.matches(before).count() != occurrences {
        return Err(io::Error::other(format!(
            "unexpected native source around {before:?}"
        )));
    }
    *source = source.replace(before, after);
    Ok(())
}

mod transport_codegen;
mod cube_fast_infer;
fn main() -> io::Result<()> {
    let args: Vec<PathBuf> = env::args_os().skip(1).map(PathBuf::from).collect();
    let [original, output] = args.as_slice() else {
        return Err(io::Error::other(
            "usage: instrument_native REGION_DEVICE_CUH OUTPUT_CUH",
        ));
    };
    let mut source = fs::read_to_string(original)?.replace("\r\n", "\n");
    replace(
        &mut source,
        "namespace region_snn",
        "namespace region_snn_training",
        2,
    )?;
    replace(
        &mut source,
        "namespace region_snn_training {",
        "namespace region_snn_training {\n\
         namespace relay_detail = region_snn::relay_detail;\n\
         using region_snn::mailbox_word_offset;\n\
         using region_snn::publish_global;\n\
         using region_snn::relay;",
        1,
    )?;
    replace(
        &mut source,
        "unsigned* shared) {\n    using namespace fast_warp;",
        "unsigned* shared, const __half* external, __half* tape, full_shd::Thresholds thresholds, full_shd::Leaks leaks,\n        full_shd::RegionDynamics dynamics, full_shd::DynamicsTape dynamics_tape, full_shd::FullTransport transport,\n        full_shd::ForwardCarryState carry, unsigned physical_block) {\n    using namespace fast_warp;",
        1,
    )?;
    replace(
        &mut source,
        "uint32_t* counts, uint32_t* sweeps) {",
        r#"uint32_t* counts, uint32_t* sweeps, const __half* external, __half* tape, full_shd::Thresholds thresholds, full_shd::Leaks leaks,
        full_shd::RegionDynamics dynamics, full_shd::DynamicsTape dynamics_tape, full_shd::FullTransport transport,
#if SHD_CUBE_INDEXED_CARRY
        const __grid_constant__ full_shd::ForwardCarry slots) {
    const unsigned physical_block = slots.indexed ? slots.block_map[blockIdx.y][GRID_CTA_X] : GRID_CTA_X;
    if (physical_block >= blocks) return;
    full_shd::ForwardCarryState carry = slots;
#else
        full_shd::ForwardCarry carry) {
    const unsigned physical_block = GRID_CTA_X;
#endif"#,
        1,
    )?;
    replace(&mut source, "template<int Regions, bool Trace, bool SecondRow, bool Relay>",
            "template<int Regions, bool Trace, bool SecondRow, bool Relay, bool AdaptiveThreshold, bool AdaptiveLeak, bool RegionalDynamics, bool Continuous, bool Fp32Weights>", 1)?;
    replace(&mut source, "template<bool Trace, bool Relay = false>",
            "template<bool Trace, bool Relay = false, bool AdaptiveThreshold = false, bool AdaptiveLeak = false, bool RegionalDynamics = false, bool Continuous = false, bool Fp32Weights = false>", 1)?;
    replace(
        &mut source,
        ",Relay>(weights,plan,",
        ",Relay,AdaptiveThreshold,AdaptiveLeak,RegionalDynamics,Continuous,Fp32Weights>(weights,plan,",
        5,
    )?;
    replace(
        &mut source,
        "counts,region_shared);",
        "counts,region_shared,external,tape,thresholds,leaks,dynamics,dynamics_tape,transport,carry,physical_block);",
        5,
    )?;
    replace(&mut source, "    const __half2 one = __float2half2_rn(1.f);",
        "    const __half2 one = __float2half2_rn(1.f);
    constexpr unsigned consumer_words = Relay ? relay_mailbox_words : max_regions_per_block;
    __half* const parameter_bank = reinterpret_cast<__half*>(shared + shared_parameter_words + consumer_words);
    __half* const firing_cutoff = parameter_bank
        + (threadIdx.x / 32) * full_shd::thresholds_per_warp;
    __half* const local_leak = firing_cutoff
        + (AdaptiveThreshold ? block_warps * full_shd::thresholds_per_warp : 0);
    if constexpr (AdaptiveThreshold || AdaptiveLeak) {
        if (lane < full_shd::thresholds_per_warp) {
            const int module = int(warp) * full_shd::thresholds_per_warp + int(lane);
            if constexpr (AdaptiveThreshold) firing_cutoff[lane] = full_shd::threshold_half(thresholds, module);
            if constexpr (AdaptiveLeak) local_leak[lane] = full_shd::leak_half(leaks, module);
        }
        __syncwarp();
    }", 1)?;
    replace(
        &mut source,
        "            const __half2 v = __hfma2(leak, extra_v[g], sum);",
        "            const __half2 a = AdaptiveLeak ? reinterpret_cast<const __half2*>(local_leak + tiles)[g] : leak;\n\
                     const __half2 v = __hfma2(a, extra_v[g], sum);",
        1,
    )?;
    replace(
        &mut source,
        "                    const __half2 v = __hfma2(leak, voltage[tile][p], input);",
        "                    const __half2 a = AdaptiveLeak ? __half2half2(local_leak[tile]) : leak;\n\
                             const __half2 v = __hfma2(a, voltage[tile][p], input);",
        1,
    )?;
    replace(
        &mut source,
        "        __half2 old_extra[pack_cuda_spikes || fuse_cuda_pairs ? 1 : pairs];",
        "        if constexpr (RegionalDynamics) {
            #pragma unroll
            for (int region = 0; region < Regions; ++region) {
                const size_t offset = size_t(tick) * region_graph::roi_count + first_roi + region;
                const unsigned count = Relay && count_mailboxes && !trace_transport
                    ? my_mask[region] : __popc(my_mask[region]);
                const auto params = region_parameters[region];
                activity[region] = full_shd::update_adaptation(activity[region], params.adapt_decay, count);
                const half incoming = __low2half(current[region]);
                const half drive = external ? external[offset] : __float2half_rn(0.f);
                current[region] = __half2half2(full_shd::apply_regional_drive(params, incoming, drive, activity[region]));
                if (lane == 0 && dynamics_tape.enabled()) {
                    dynamics_tape.adaptation[offset] = activity[region];
                    dynamics_tape.incoming[offset] = incoming;
                    dynamics_tape.portal_count[offset] = static_cast<std::uint8_t>(count);
                }
            }
        } else if (external != nullptr) {\n\
                 #pragma unroll\n\
                 for (int region = 0; region < Regions; ++region) {\n\
                     const __half drive = external[size_t(tick) * region_graph::roi_count + first_roi + region];\n\
                     current[region] = __hadd2(current[region], __halves2half2(drive, drive));\n\
                 }\n\
             }\n\
             __half* frame = cube_counts ? nullptr : tape + (size_t(tick) * warps + warp) * cells;\n\
             __half2 old_extra[pack_cuda_spikes || fuse_cuda_pairs ? 1 : pairs];",
        1,
    )?;
    replace(
        &mut source,
        "    // Keep one mailbox sample and one spike update per logical tick.",
        "    full_shd::PackedRegionDynamics region_parameters[Regions];
    half activity[Regions] = {};
    const bool trace_transport = RegionalDynamics && full_shd::transport_tracing(transport);
#if defined(SHD_CUBE_COUNTS) && SHD_CUBE_COUNTS
    constexpr bool cube_counts = RegionalDynamics && Continuous && !Fp32Weights;
#else
    constexpr bool cube_counts = false;
#endif
    // Inference-only ABI: tape contains two arrays of ROI counts, no trajectory.
    unsigned cube_pairs[Regions] = {};
#ifdef SHD_CUBE_TRAIN
    constexpr bool track_counts = RegionalDynamics && Continuous && !Fp32Weights;
#else
    constexpr bool track_counts = cube_counts;
#endif
    if constexpr (cube_counts) {
        static_assert(15 * cells < 65536 && region_graph::roi_count == 998);
        if (ticks != 25 || carry.resuming() || dynamics_tape.enabled() || trace_transport)
            asm volatile(\"trap;\");
    }
    if constexpr (RegionalDynamics) {
        #pragma unroll
        for (int region = 0; region < Regions; ++region)
            region_parameters[region] = full_shd::pack_region_dynamics(dynamics, first_roi + region);
    }
    // Keep one mailbox sample and one spike update per logical tick.",
        1,
    )?;
    replace(
        &mut source,
        "                if constexpr (Relay && count_mailboxes)\n                    my_mask[region] = __reduce_add_sync(0xffffffffu, static_cast<unsigned>(fired));\n                else\n                    my_mask[region] = __ballot_sync(0xffffffffu, fired);",
        "                if constexpr (Relay && count_mailboxes) {
                    if (trace_transport) my_mask[region] = __ballot_sync(0xffffffffu, fired);
                    else my_mask[region] = __reduce_add_sync(0xffffffffu, static_cast<unsigned>(fired));
                } else my_mask[region] = __ballot_sync(0xffffffffu, fired);",
        1,
    )?;
    replace(
        &mut source,
        "                    ring_store(addr, my_mask[region]);\n                    if ((!Relay || !relay_detail::forward_output) && send_global && ((publish_routes >> region) & 1u))\n                        publish_global<Relay>(global_boxes, first_roi + region, my_mask[region]);",
        "                    const unsigned publication = trace_transport
                        ? full_shd::transport_publish(transport, tick, first_roi + region, my_mask[region])
                        : my_mask[region];
                    ring_store(addr, publication);
                    if ((!Relay || !relay_detail::forward_output) && send_global && ((publish_routes >> region) & 1u))
                        publish_global<Relay>(global_boxes, first_roi + region, publication);",
        1,
    )?;
    replace(
        &mut source,
        "        const unsigned spikes_a = Relay && count_mailboxes ? raw_a : __popc(raw_a);\n        const unsigned spikes_b = Relay && count_mailboxes ? raw_b : __popc(raw_b);",
        "        const unsigned spikes_a = trace_transport
            ? full_shd::transport_observe(transport, tick, warp, lane, raw_a)
            : (Relay && count_mailboxes ? raw_a : __popc(raw_a));
        const unsigned spikes_b = SecondRow && trace_transport
            ? full_shd::transport_observe(transport, tick, warp, lane + 32, raw_b)
            : (Relay && count_mailboxes ? raw_b : __popc(raw_b));",
        1,
    )?;
    replace(
        &mut source,
        "            const unsigned fired = __hge2_mask(v, one);",
        r#"            __half2 theta = AdaptiveThreshold
                ? reinterpret_cast<const __half2*>(firing_cutoff + tiles)[g] : one;
#if SHD_CUBE_INDEXED_CARRY && defined(SHD_CUBE_EVENT_CELLS) && SHD_CUBE_EVENT_CELLS
            if (g == pairs - 1 && event_cells) {
                // Current low-half voltage is the opening impulse at tick 0,
                // then a unit autapse from this cell's real previous spike.
                // The paired high half retains its original LIF dynamics.
                const unsigned prior = pack_cuda_spikes ? ((previous_extra >> g) & 1u)
                    : unsigned((pack_half2(extra_spikes[g]) & 0xffffu) != 0);
                const unsigned bit = tick == 0 ? event_seed : prior;
                v = unpack_half2((pack_half2(v) & 0xffff0000u) | (bit * 0x3c00u));
                theta = unpack_half2((pack_half2(theta) & 0xffff0000u) | 0x3c00u);
            }
#endif
#ifdef SHD_CUBE_EVENT_TRAIN
            // A unit self-loop repeats the rollout spike over this window.
            // Store the calibrated threshold for the training tape decoder.
            if (carry.event_training && warp < 9 && g == pairs - 1) {
                const bool bit = carry.event_training[(tick / 25)*288 + warp*32+lane] != 0.f;
                v = __halves2half2(bit ? __low2half(theta) : __float2half_rn(0.f), __high2half(v));
            }
#endif
            const unsigned fired = __hge2_mask(v, theta);
            if constexpr (track_counts) {
                cube_pairs[region] += fired & 0x00010001u;
            }
            if constexpr (!cube_counts) {
#ifdef SHD_MAST_STREAM
              if(dynamics_tape.enabled()||tick+2>=ticks){
#endif
                frame[tensor_cells + 64 * g + lane] = __low2half(v);
                frame[tensor_cells + 64 * g + lane + 32] = __high2half(v);
#ifdef SHD_MAST_STREAM
              }
#endif
            }"#,
        1,
    )?;
    replace(
        &mut source,
        "            extra_v[g] = unpack_half2(pack_half2(v) & ~fired);",
        "            if constexpr (RegionalDynamics)
                extra_v[g] = full_shd::reset_voltage(v, theta, region_parameters[region].reset_mix, fired);
            else extra_v[g] = unpack_half2(pack_half2(v) & ~fired);",
        1,
    )?;
    replace(
        &mut source,
        "                    const __half2 fired = __hge2(v, one);",
        "                    const __half theta = AdaptiveThreshold ? firing_cutoff[tile] : __low2half(one);
                    const __half2 cutoff = __half2half2(theta);
                    const unsigned mask = RegionalDynamics ? __hge2_mask(v, cutoff) : 0;
                    const __half2 fired = RegionalDynamics ? unpack_half2(mask & pack_half2(one)) : __hge2(v, cutoff);
                    if constexpr (track_counts) {
                        cube_pairs[region] += mask & 0x00010001u;
                    }
                    if constexpr (!cube_counts) {
#ifdef SHD_MAST_STREAM
                      if(dynamics_tape.enabled()
#ifdef SHD_WHOLE
                         ||tick+2>=ticks
#endif
                      ){
#endif
                        frame[128 * tile + 64 * p + lane] = __low2half(v);
                        frame[128 * tile + 64 * p + lane + 32] = __high2half(v);
#ifdef SHD_MAST_STREAM
                      }
#endif
                    }",
        1,
    )?;
    replace(
        &mut source,
        "                    voltage[tile][p] = __hfma2(__hneg2(v), fired, v);",
        "                    if constexpr (RegionalDynamics)
                        voltage[tile][p] = full_shd::reset_voltage(v, cutoff, region_parameters[region].reset_mix, mask);
                    else voltage[tile][p] = __hfma2(__hneg2(v), fired, v);",
        1,
    )?;
    carry_stream(&mut source)?;
    fp32_recurrence(&mut source)?;
    transport_codegen::inject(&mut source)?;
    cube_fast_infer::inject(&mut source)?;
    event_half_slab(&mut source)?;
    // Plans, state, relay and all warp slabs address the physical block.
    source = source.replace("blockIdx.x","physical_block").replace("GRID_CTA_X","blockIdx.x");
    if let Ok(kind)=std::env::var("MAST_TOPOLOGY"){
        if kind=="block"||kind=="warp" {
            replace(&mut source,"relay(sources + 1, sources[0], boxes, mirrors, done, block_sweeps, mailboxes, first, count);","/* No cross-block traffic. */",1)?;
            if kind=="warp" {
                let start=source.find("                    const unsigned publication = trace_transport").unwrap();
                let end=start+source[start..].find("        const auto recurrence =").unwrap();
                source.replace_range(start..end,"                }\n            }\n        }\n");
                let start=source.find("        const unsigned spikes_a = trace_transport").unwrap();
                let end=start+source[start..].find("        const unsigned packed_current =").unwrap();
                source.replace_range(start..end,"        constexpr unsigned spikes_a=0, spikes_b=0;\n");
            }
        }
    }
    if std::env::var_os("SHD_LOCKSTEP").is_some(){
        replace(&mut source,"relay(sources + 1, sources[0], boxes, mirrors, done, block_sweeps, mailboxes, first, count);","/* all workers publish directly */",1)?;
        let begin=source.find("                    ring_store(addr, publication);").unwrap();
        let end=begin+source[begin..].find("        const auto recurrence =").unwrap();
        source.replace_range(begin..end,r#"                    global_boxes[(tick&1u)*region_graph::roi_count+first_roi+region]=publication;
                }
            }
        }
        // Workers only. The relay warp waits at the final CTA barrier.
        static_assert(block_threads==384 && blocks==46);
        auto ready=global_boxes+2*region_graph::roi_count;
        asm volatile("barrier.sync 1, 384;" ::: "memory");
        if(threadIdx.x==0)
            cuda::atomic_ref<unsigned,cuda::thread_scope_device>(ready[physical_block]).store(tick+1,cuda::memory_order_release);
        if(threadIdx.x<blocks)
            while(cuda::atomic_ref<unsigned,cuda::thread_scope_device>(ready[threadIdx.x]).load(cuda::memory_order_acquire)<tick+1){}
        asm volatile("barrier.sync 1, 384;" ::: "memory");
        const auto receive=[&](unsigned route){
            unsigned slot=(route>>route_slot_shift)&route_slot_limit;
            unsigned roi=slot+((route&remote_flag)?0u:plan[2]);
            return route ? global_boxes[(tick&1u)*region_graph::roi_count+roi] : 0u;
        };
        unsigned raw_a=receive(route_a),raw_b=SecondRow?receive(route_b):0u;
"#);
    }
    if std::env::var_os("SHD_BISTABLE").is_some() {
        for prior in ["extra_v[g]", "voltage[tile][p]"] {
            replace(&mut source, &format!("__hfma2(a, {prior},"),
                    &format!("full_shd::membrane_step(a, {prior},"), 1)?;
        }
    }
    fs::write(output, source)
}

fn event_half_slab(source: &mut String) -> io::Result<()> {
    source.insert_str(0, "#if defined(SHD_CUBE_HALF_SLAB) && SHD_CUBE_HALF_SLAB\n#include \"training/shd/cube_half_slab.cuh\"\n#endif\n");
    replace(
        source,
        "    const float* slab = weights + size_t(warp) * weight_stride;",
        r#"#if defined(SHD_CUBE_HALF_SLAB) && SHD_CUBE_HALF_SLAB
    const bool half_slab = cube_fast && carry.event_spikes != nullptr;
#else
    constexpr bool half_slab = false;
#endif
    const float* slab = weights + size_t(half_slab ? 0 : warp) * weight_stride;"#,
        1,
    )?;
    // The prepacked branch populates exactly the same warp-local shared
    // memory and register operands. Never send a non-event call down it.
    replace(
        source,
        "    if constexpr (!Fp32Weights) {\n    #pragma unroll\n    for (int m = 0; m < tiles; ++m) {\n        rows[m]",
        r#"#if defined(SHD_CUBE_HALF_SLAB) && SHD_CUBE_HALF_SLAB
    static_assert(!cube_fast || (tiles == 12 && pairs == 6 && inputs == 2 &&
        shared_tensor == 4 && !shared_tensor_bias && !ldmatrix_weights &&
        vector == 1 && shared_edges == pairs * inputs && !lattice_return_pairs));
    if (half_slab) {
        const auto& bank = reinterpret_cast<const cube_half_slab::Warp*>(weights)[warp];
        #pragma unroll
        for (int m=0; m<tiles; ++m) {
            const uint4 row = bank.rows[m][lane];
            const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(
                shared + 4 * (m * block_threads + threadIdx.x)));
            asm volatile("st.shared.v4.u32 [%0],{%1,%2,%3,%4};" :: "r"(addr),
                "r"(row.x), "r"(row.y), "r"(row.z), "r"(row.w) : "memory");
            const uint2 b = bank.bias[m][lane];
            bias[m].b[0] = b.x;
            bias[m].b[1] = b.y;
        }
        #pragma unroll
        for (int g=0; g<pairs; ++g) {
            const uint2 e = bank.edges[g][lane];
            const uint2 b = bank.bias_return[g][lane];
            reinterpret_cast<uint2*>(edge_cache)[g*block_threads+threadIdx.x] = e;
            extra_bias[g] = unpack_half2(b.x);
            extra_return[g] = unpack_half2(b.y);
        }
    } else
#endif
    if constexpr (!Fp32Weights) {
    #pragma unroll
    for (int m = 0; m < tiles; ++m) {
        rows[m]"#,
        1,
    )
}

fn fp32_recurrence(source: &mut String) -> io::Result<()> {
    replace(
        source,
        "// Each warp is a self-contained LIF loop.",
        r#"struct FloatDrive { float2 pair[2]; };

// Each lane owns two output columns in each of two rows. A B fragment keeps
// the source in FP16 only because every spike is exactly 0 or 1.
__device__ __noinline__ FloatDrive recurrence_float(const float* weights, const float* bias,
                                                    fast_warp::SpikeTile source, unsigned lane) {
    FloatDrive sum{{make_float2(bias[lane], bias[lane + 32]),
                    make_float2(bias[lane + 64], bias[lane + 96])}};
    const unsigned row = lane >> 2;
    const unsigned column = 2 * (lane & 3);
    #pragma unroll 1
    for (unsigned k = 0; k < 16; ++k) {
        const unsigned fragment = source.b[k >> 3];
        const unsigned source_lane = 4 * column + ((k & 7) >> 1);
        const unsigned shift = 16 * (k & 1);
        const bool spike0 = (__shfl_sync(0xffffffffu, fragment, source_lane) >> shift) & 0x3c00;
        const bool spike1 = (__shfl_sync(0xffffffffu, fragment, source_lane + 4) >> shift) & 0x3c00;
        const float a0 = weights[16 * row + k];
        const float a1 = weights[16 * (row + 8) + k];
        sum.pair[0].x += spike0 ? a0 : 0.f;
        sum.pair[0].y += spike1 ? a0 : 0.f;
        sum.pair[1].x += spike0 ? a1 : 0.f;
        sum.pair[1].y += spike1 ? a1 : 0.f;
    }
    return sum;
}

__device__ __forceinline__ float2 add_float_synapse(float2 sum, float low, float high, __half2 spike) {
    return make_float2(fmaf(low, __half2float(__low2half(spike)), sum.x),
                       fmaf(high, __half2float(__high2half(spike)), sum.y));
}

__device__ __forceinline__ __half2 integrate_float(__half2 leak, __half2 previous, float2 input) {
    return __floats2half2_rn(fmaf(__half2float(__low2half(leak)), __half2float(__low2half(previous)), input.x),
                            fmaf(__half2float(__high2half(leak)), __half2float(__high2half(previous)), input.y));
}

// Each warp is a self-contained LIF loop."#,
        1,
    )?;
    replace(
        source,
        "    constexpr int vector = Relay ? cuda_weight_vector : 0;",
        r#"    constexpr int vector = Relay && !Fp32Weights ? cuda_weight_vector : 0;
    constexpr int warmed_tiles = Fp32Weights ? 0 : early_tiles;
    static_assert(!Fp32Weights || (!clique && !lattice_return_pairs && groups == 2 * pairs));
    using Drive = std::conditional_t<Fp32Weights, FloatDrive, SpikeTile>;"#,
        1,
    )?;
    replace(
        source,
        "    #pragma unroll\n    for (int m = 0; m < tiles; ++m) {\n        rows[m]",
        "    if constexpr (!Fp32Weights) {\n    #pragma unroll\n    for (int m = 0; m < tiles; ++m) {\n        rows[m]",
        1,
    )?;
    replace(
        source,
        "    const __half2 leak = __float2half2_rn(FAST_LIF_LEAK);",
        "    }\n\n    const __half2 leak = __float2half2_rn(FAST_LIF_LEAK);",
        1,
    )?;
    replace(
        source,
        "#if HYBRID_REGION_TICK_UNROLL > 1\n    HYBRID_REGION_PRAGMA(unroll HYBRID_REGION_TICK_UNROLL)\n#endif",
        "    constexpr int loop_unroll = Fp32Weights ? 1 : HYBRID_REGION_TICK_UNROLL;\n    #pragma unroll loop_unroll",
        1,
    )?;
    replace(
        source,
        "        const auto recurrence = [&](int tile, SpikeTile source) {\n            RowWeights w;",
        r#"        const auto recurrence = [&](int tile, SpikeTile source) -> Drive {
            if constexpr (Fp32Weights) {
                return recurrence_float(slab + tile * 256, tensor_bias + tile * 128, source, lane);
            } else {
            RowWeights w;"#,
        1,
    )?;
    replace(
        source,
        "            return drive;\n        };\n        // Execute independent MMA before consuming the mailbox loads.\n        SpikeTile warmed[early_tiles ? early_tiles : 1];",
        r#"            return drive;
            }
        };
        // Execute independent MMA before consuming the mailbox loads.
        Drive warmed[warmed_tiles ? warmed_tiles : 1];"#,
        1,
    )?;
    replace(source, "m < early_tiles;", "m < warmed_tiles;", 1)?;
    replace(
        source,
        "                SpikeTile drive = step < early_tiles ? warmed[step] : recurrence(tile, next);",
        "                Drive drive = step < warmed_tiles ? warmed[step] : recurrence(tile, next);",
        1,
    )?;
    replace(
        source,
        "            __half2 sum = __hadd2(extra_bias[g], current[region]);",
        r#"            const __half2 a = AdaptiveLeak ? reinterpret_cast<const __half2*>(local_leak + tiles)[g] : leak;
            __half2 v = [&] {
                if constexpr (Fp32Weights) {
                    const int index = 64 * g + lane;
                    const float regional_input = __half2float(__low2half(current[region]));
                    float2 sum = make_float2(cuda_bias[index] + regional_input, cuda_bias[index + 32] + regional_input);
                    #pragma unroll
                    for (int e = 0; e < inputs; ++e) {
                        const SpikeTile source = e == 0 ? source0 : source1;
                        const float* w = cuda_weights + (2 * g * inputs + e) * 32 + lane;
                        sum = add_float_synapse(sum, w[0], w[inputs * 32], unpack_half2(source.b[slot % 2]));
                    }
                    return integrate_float(a, extra_v[g], sum);
                } else {
            __half2 sum = __hadd2(extra_bias[g], current[region]);"#,
        1,
    )?;
    replace(
        source,
        "            const __half2 a = AdaptiveLeak ? reinterpret_cast<const __half2*>(local_leak + tiles)[g] : leak;\nconst __half2 v = __hfma2(a, extra_v[g], sum);",
        "                    return __hfma2(a, extra_v[g], sum);\n                }\n            }();",
        1,
    )?;
    replace(
        source,
        "                        const __half2 dst = unpack_half2(drive.b[slot % 2]);\n",
        "",
        1,
    )?;
    replace(
        source,
        "                        if (!Relay || g >= lattice_return_pairs)\n                            drive.b[slot % 2] = pack_half2(__hfma2(extra_return[g], previous, dst));",
        r#"                        if constexpr (Fp32Weights) {
                            const int index = 64 * g + lane;
                            auto& sum = drive.pair[slot % 2];
                            sum = add_float_synapse(sum, return_weights[index], return_weights[index + 32], previous);
                        } else if (!Relay || g >= lattice_return_pairs) {
                            const __half2 dst = unpack_half2(drive.b[slot % 2]);
                            drive.b[slot % 2] = pack_half2(__hfma2(extra_return[g], previous, dst));
                        }"#,
        1,
    )?;
    replace(
        source,
        "                    const __half2 input = __hadd2(unpack_half2(drive.b[p]), current[region]);\n                    const __half2 a = AdaptiveLeak ? __half2half2(local_leak[tile]) : leak;\nconst __half2 v = __hfma2(a, voltage[tile][p], input);",
        r#"                    const __half2 a = AdaptiveLeak ? __half2half2(local_leak[tile]) : leak;
                    const __half2 v = [&] {
                        if constexpr (Fp32Weights) {
                            const float incoming = __half2float(__low2half(current[region]));
                            const float2 sum = drive.pair[p];
                            return integrate_float(a, voltage[tile][p], make_float2(sum.x + incoming, sum.y + incoming));
                        } else {
                            const __half2 input = __hadd2(unpack_half2(drive.b[p]), current[region]);
                            return __hfma2(a, voltage[tile][p], input);
                        }
                    }();"#,
        1,
    )?;
    Ok(())
}

fn carry_stream(source: &mut String) -> io::Result<()> {
    replace(
        source,
        "constexpr size_t relay_shared_bytes",
        "constexpr unsigned relay_carry_words = max_regions_per_block + region_graph::roi_count;\n\
         constexpr size_t relay_shared_bytes",
        1,
    )?;
    replace(
        source,
        "    // Keep one mailbox sample and one spike update per logical tick.",
        r#"    if constexpr (Continuous) {
        static_assert(Relay && RegionalDynamics);
        if (carry.resuming()) {
            #pragma unroll
            for (int region = 0; region < Regions; ++region)
                activity[region] = carry.activity[first_roi + region];
            if constexpr (cube_packed_carry) {
                const auto load_pair = [&](unsigned pair, __half2& v) {
                    const size_t slot = size_t(warp) * (cells / 64) + pair;
                    v = unpack_half2(reinterpret_cast<const uint32_t*>(carry.previous_voltage)[32 * slot + lane]);
                    const uint32_t lo = carry.previous_spikes[2 * slot];
                    const uint32_t hi = carry.previous_spikes[2 * slot + 1];
                    return ((lo >> lane) & 1u) | (((hi >> lane) & 1u) << 16);
                };
                #pragma unroll
                for (int m = 0; m < tiles; ++m) {
                    #pragma unroll
                    for (int p = 0; p < 2; ++p)
                        spikes[m].b[p] = load_pair(2 * m + p, voltage[m][p]) * 0x3c00u;
                }
                #pragma unroll
                for (int g = 0; g < pairs; ++g) {
                    const unsigned fired = load_pair(2 * tiles + g, extra_v[g]);
                    if constexpr (pack_cuda_spikes)
                        packed_extra |= fired << g;
                    else
                        extra_spikes[g] = unpack_half2(fired * (g < lattice_return_pairs ? 0xffffu : 0x3c00u));
                }
            } else {
            #pragma unroll
            for (int m = 0; m < tiles; ++m) {
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const size_t index = size_t(warp) * cells + 128 * m + 64 * p + lane;
                    voltage[m][p] = __floats2half2_rn(carry.previous_voltage[index], carry.previous_voltage[index + 32]);
                    spikes[m].b[p] = (carry.previous_spikes[index]
                        | (carry.previous_spikes[index + 32] << 16)) * 0x3c00u;
                }
            }
            #pragma unroll
            for (int g = 0; g < pairs; ++g) {
                const size_t index = size_t(warp) * cells + tensor_cells + 64 * g + lane;
                extra_v[g] = __floats2half2_rn(carry.previous_voltage[index], carry.previous_voltage[index + 32]);
                const unsigned fired = carry.previous_spikes[index] | (carry.previous_spikes[index + 32] << 16);
                if constexpr (pack_cuda_spikes)
                    packed_extra |= fired << g;
                else
                    extra_spikes[g] = unpack_half2(fired * (g < lattice_return_pairs ? 0xffffu : 0x3c00u));
            }
            }
        }
    }
#if SHD_CUBE_INDEXED_CARRY && defined(SHD_CUBE_EVENT_CELLS) && SHD_CUBE_EVENT_CELLS
    static_assert(cells == 1920 && tensor_cells == 1536 && pairs == 6 && warps == 552);
    // warp is the state/weight slab after the scheduler's within-CTA permutation.
    const bool event_cells = cube_packed_carry && carry.event_spikes && warp < 9;
    const size_t event_word = (size_t(blockIdx.y) * warps + warp) * (cells / 32)
                            + (tensor_cells + (pairs - 1) * 64) / 32;
    unsigned event_seed = 0;
    if (event_cells) {
        const unsigned input = lane == 0 ? carry.event_input[blockIdx.y*9+warp] : 0;
        event_seed = (__shfl_sync(0xffffffffu, input, 0) >> lane) & 1u;
    }
#endif
    // Keep one mailbox sample and one spike update per logical tick."#,
        1,
    )?;
    replace(
        source,
        "    }\n    #pragma unroll\n    for (int m = 0; m < tiles; ++m) {\n        #pragma unroll\n        for (int p = 0; p < 2; ++p) {\n            const size_t index",
        r#"        if constexpr (track_counts) {
            if constexpr (!cube_counts) {
                // The running counters reset only at the original boundaries.
                // Extra copies are prefixes of one of the two trained windows.
                if (carry.cube_partial && carry.cube_totals && (tick == 4 || tick == 14 || tick == 19)) {
                    const unsigned slot = tick == 4 ? 2u : tick == 14 ? 3u : 4u;
                    const unsigned base = slot * region_graph::roi_count + first_roi;
                    #pragma unroll
                    for (int region = 0; region < Regions; ++region) {
                        const unsigned both = __reduce_add_sync(0xffffffffu, cube_pairs[region]);
                        if (lane == 0) carry.cube_totals[base + region] = (both & 0xffffu) + (both >> 16);
                    }
                }
            }
            if ((cube_counts || carry.cube_totals) && (tick == 9 || tick == 24)) {
                // One warp owns each ROI. Even a fully firing warp cannot carry
                // between the low and high half2 counters during either window.
                const unsigned base = (tick < 10 ? 0u : region_graph::roi_count) + first_roi;
                #pragma unroll
                for (int region = 0; region < Regions; ++region) {
                    const unsigned both = __reduce_add_sync(0xffffffffu, cube_pairs[region]);
                    auto* result = cube_counts ? reinterpret_cast<unsigned*>(tape) : carry.cube_totals;
                    if (lane == 0) result[base + region] = (both & 0xffffu) + (both >> 16);
                    cube_pairs[region] = 0;
                }
            }
        }
    }
    // Return to the caller so it still publishes the relay completion flag.
#if SHD_CUBE_INDEXED_CARRY && defined(SHD_CUBE_EVENT_CELLS) && SHD_CUBE_EVENT_CELLS
    // The packed path below already stores this ballot when saving a layer.
    if (event_cells && !carry.saving_path()) {
        const unsigned low = pack_cuda_spikes ? ((packed_extra >> (pairs - 1)) & 1u)
            : (pack_half2(extra_spikes[pack_cuda_spikes ? 0 : pairs - 1]) & 0xffffu);
        const unsigned last = __ballot_sync(0xffffffffu, low != 0);
        if (lane == 0) carry.event_spikes[event_word] = last;
    }
#endif
    if constexpr (cube_counts) if (!carry.saving_path()) return;
    if constexpr (track_counts) if (carry.cube_totals) return;
    if constexpr (Continuous) {
        if (lane == 0) {
            #pragma unroll
            for (int region = 0; region < Regions; ++region)
                carry.activity[first_roi + region] = activity[region];
        }
    }
    if constexpr (cube_packed_carry) {
        static_assert(cells % 64 == 0 && 2 * tiles + pairs == cells / 64);
        const auto store_pair = [&](unsigned pair, __half2 v, unsigned bits) {
            const size_t slot = size_t(warp) * (cells / 64) + pair;
            reinterpret_cast<uint32_t*>(out_v)[32 * slot + lane] = pack_half2(v);
            const uint32_t lo = __ballot_sync(0xffffffffu, bits & 0xffffu);
            const uint32_t hi = __ballot_sync(0xffffffffu, bits >> 16);
            if (lane < 2) out_spikes[2 * slot + lane] = lane ? hi : lo;
        };
        #pragma unroll
        for (int m = 0; m < tiles; ++m) {
            #pragma unroll
            for (int p = 0; p < 2; ++p)
                store_pair(2 * m + p, voltage[m][p], spikes[m].b[p]);
        }
        #pragma unroll
        for (int g = 0; g < pairs; ++g) {
            const unsigned bits = pack_cuda_spikes ? (packed_extra >> g) & 0x00010001u
                                                    : pack_half2(extra_spikes[g]);
            store_pair(2 * tiles + g, extra_v[g], bits);
        }
        return; // The calling kernel still signals completion and drains the relay.
    }
    #pragma unroll
    for (int m = 0; m < tiles; ++m) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const size_t index"#,
        1,
    )?;
    replace(
        source,
        "    if constexpr (Relay) {\n        for (unsigned slot = threadIdx.x; slot < relay_mailbox_words;",
        r#"    // Grid y selects the parent. Only parameters and the immutable routing plan are shared.
#if defined(SHD_CUBE_TRAIN) || defined(SHD_CUBE_COUNTS)
    if constexpr (RegionalDynamics && Continuous && !Fp32Weights) {
        const unsigned i = blockIdx.y;
        const size_t offset = size_t(i) * region_graph::roi_count * 25;
        boxes += i * mailbox_word_offset<true>(region_graph::roi_count);
        external += offset;
        carry.relay += size_t(i) * blocks * relay_carry_words;
#ifdef SHD_CUBE_COUNTS
        tape += i * 4 * region_graph::roi_count;
#if defined(SHD_CUBE_PATH) && SHD_CUBE_PATH && SHD_CUBE_COUNTS
        if (carry.saving_path()) {
            constexpr size_t stride = size_t(warps) * cells;
            constexpr size_t v_words = cube_packed_carry ? stride / 2 : stride;
            constexpr size_t s_words = cube_packed_carry ? stride / 32 : stride;
            size_t dst = i;
#if SHD_CUBE_INDEXED_CARRY
            if (slots.indexed) dst = slots.dst_slot[i][blockIdx.x];
#endif
            voltage += dst * v_words;
            spikes += dst * s_words;
            carry.activity += size_t(i) * region_graph::roi_count;
            if (carry.resuming()) {
#if SHD_CUBE_INDEXED_CARRY
                const size_t src = slots.indexed ? slots.src_slot[i][blockIdx.x] : slots.parents[i];
#else
                const size_t src = carry.parents[i];
#endif
                carry.previous_voltage += src * v_words;
                carry.previous_spikes += src * s_words;
            }
        }
#endif
#else
        if (carry.cube_totals) {
            carry.cube_totals += i * (carry.cube_partial ? 5 : 2) * region_graph::roi_count;
            tape += size_t(i) * 25 * warps * cells;
            dynamics_tape.adaptation += offset;
            dynamics_tape.incoming += offset;
            dynamics_tape.portal_count += offset;
            transport.published_masks += offset;
            transport.observed += size_t(i) * 25 * warps * full_shd::transport_slots;
        }
#endif
    }
#endif
    uint32_t* saved_relay = nullptr;
    if constexpr (Continuous) saved_relay = carry.relay + size_t(blockIdx.x) * relay_carry_words;
    if constexpr (Relay) {
        for (unsigned slot = threadIdx.x; slot < relay_mailbox_words;"#,
        1,
    )?;
    replace(
        source,
        "slot += blockDim.x) mailboxes[slot] = 0;",
        "slot += blockDim.x)\n            mailboxes[slot] = Continuous && carry.resuming() && slot < relay_carry_words\n                ? saved_relay[slot] : 0;",
        1,
    )?;
    replace(
        source,
        "            return;\n        }\n    }\n    // A warp chooses",
        "            if constexpr (!Continuous) return;\n        }\n    }\n    if (!Continuous || local_warp < block_warps) {\n    // A warp chooses",
        1,
    )?;
    replace(
        source,
        "            fast_warp::ring_store(address, 1);\n        }\n    }\n}",
        r#"            fast_warp::ring_store(address, 1);
        }
    }
    }
    if constexpr (Continuous) {
        // A chunk ends after all compute and relay writers finish. Preserve
        // their exact last values, even if a mirror lags its global slot.
        __syncthreads();
        for (unsigned slot = threadIdx.x; slot < relay_carry_words; slot += blockDim.x)
            saved_relay[slot] = mailboxes[slot];
    }
}"#,
        1,
    )
}
