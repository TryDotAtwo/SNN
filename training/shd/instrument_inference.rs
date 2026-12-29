use std::{env, fs, io, path::PathBuf};

fn replace(source: &mut String, old: &str, new: &str, expected: usize) -> io::Result<()> {
    if source.matches(old).count() != expected {
        return Err(io::Error::other(format!(
            "unexpected native source around {old:?}"
        )));
    }
    *source = source.replace(old, new);
    Ok(())
}

fn variant(source: &mut String, mode: &str) -> io::Result<()> {
    let (count_mode, mod_bin) = mode
        .strip_suffix("-mod")
        .map_or((mode, false), |mode| (mode, true));
    let cuda_count = "            region_spikes[region] += __popc(fired & 0x00010001u);";
    let tensor_count =
        "                    region_spikes[region] += __popc(spikes[tile].b[p] & 0x04000400u);";
    let roi_sum = "                const unsigned count = __reduce_add_sync(0xffffffffu, region_spikes[region]);";
    match count_mode {
        "popcount" => {}
        "half2" => {
            replace(
                source,
                "    unsigned region_spikes[Regions] = {};",
                "    __half2 region_spikes[Regions] = {};",
                1,
            )?;
            replace(
                source,
                cuda_count,
                "            const __half2 emitted = unpack_half2(pack_half2(one) & fired);
            region_spikes[region] = __hadd2(region_spikes[region], emitted);",
                1,
            )?;
            replace(source, tensor_count, "                    region_spikes[region] = __hadd2(region_spikes[region], fired);", 1)?;
            replace(
                source,
                roi_sum,
                "                const auto emitted = region_spikes[region];
                const unsigned count = __reduce_add_sync(0xffffffffu,
                    __half2uint_rn(__low2half(emitted)) + __half2uint_rn(__high2half(emitted)));",
                1,
            )?;
            replace(
                source,
                "                region_spikes[region] = 0;",
                "                region_spikes[region] = __float2half2_rn(0.0f);",
                1,
            )?;
        }
        "packed" | "packed-mask" | "packed-signed" => {
            // Each 16-bit field covers one of the original FP16 neurons. Even
            // after the warp reduction each field is below (1920 * 10) and
            // therefore cannot carry into the adjacent field.
            replace(
                source,
                cuda_count,
                "            region_spikes[region] += fired & 0x00010001u;",
                1,
            )?;
            replace(
                source,
                tensor_count,
                if count_mode != "packed" {
                    "                    const unsigned emitted = RegionalDynamics ? mask : (spikes[tile].b[p] >> 10);
                    region_spikes[region] += emitted & 0x00010001u;"
                } else {
                    "                    region_spikes[region] += (spikes[tile].b[p] & 0x04000400u) >> 10;"
                },
                1,
            )?;
            replace(source, roi_sum, "                const unsigned packed = __reduce_add_sync(0xffffffffu, region_spikes[region]);
                const unsigned count = (packed & 0xffffu) + (packed >> 16);", 1)?;
            if count_mode == "packed-signed" {
                replace(
                    source,
                    "namespace region_snn_inference {",
                    "#define SHD_NATIVE_SIGNED_SPIKE_COUNTS 1\nnamespace region_snn_inference {",
                    1,
                )?;
                replace(
                    source,
                    "unsigned ticks, int poll,",
                    "unsigned ticks, bool signed_counts, int poll,",
                    1,
                )?;
                replace(
                    source,
                    "unsigned ticks, int period, uint32_t* final_current,",
                    "unsigned ticks, bool signed_counts, int period, uint32_t* final_current,",
                    1,
                )?;
                replace(source, ",ticks,poll,", ",ticks,signed_counts,poll,", 5)?;
                replace(
                    source,
                    "if (lane == 0) bin_out[region] = count;",
                    "if (lane == 0) bin_out[region] = signed_counts ? packed : count;",
                    1,
                )?;
            }
        }
        "tile-popc" => {
            // In each word and half-lane, bits 0..7 are one bit per
            // fragment of up to four Tensor tiles and bits 8..15 are CUDA
            // pairs. Tile and CUDA indices select disjoint bits regardless
            // of the order in which the warp updates its neurons.
            replace(
                source,
                "        const unsigned previous_extra = packed_extra;",
                "        static_assert(pairs <= 8 && tiles % Regions == 0);
        constexpr unsigned count_span = tiles / Regions;
        constexpr unsigned count_words = (count_span + 3) / 4;
        unsigned emitted_flags[Regions][count_words] = {};
        const unsigned previous_extra = packed_extra;",
                1,
            )?;
            replace(
                source,
                cuda_count,
                "            const unsigned cuda_bit = 8 + g - (pairs / Regions) * region;
            const unsigned word = (slot / 2 % count_span) / 4;
            emitted_flags[region][word] |= fired & (0x00010001u << cuda_bit);",
                1,
            )?;
            replace(
                source,
                tensor_count,
                "                    const unsigned emitted = RegionalDynamics ? mask : __hge2_mask(v, tile_threshold);
                    const unsigned local_tile = tile % count_span;
                    const unsigned tensor_bit = 2 * (local_tile % 4) + p;
                    emitted_flags[region][local_tile / 4] |= emitted & (0x00010001u << tensor_bit);",
                1,
            )?;
            replace(
                source,
                "        }\n        if (++bin_tick == full_shd::inference_bin_ticks) {",
                "            #pragma unroll
            for (unsigned word = 0; word < count_words; ++word)
                region_spikes[region] += __popc(emitted_flags[region][word]);
        }
        if (++bin_tick == full_shd::inference_bin_ticks) {",
                1,
            )?;
        }
        "no-count" => {
            // Diagnostic only. Preserve the launch, SHD drive and the
            // output stores, but replace counting with a zero in each bin.
            replace(source, cuda_count, "", 1)?;
            replace(source, tensor_count, "", 1)?;
            replace(source, "    unsigned region_spikes[Regions] = {};\n", "", 1)?;
            replace(source, roi_sum, "", 1)?;
            replace(source, "                if (lane == 0) bin_out[region] = count;",
                "                if (lane == 0) bin_out[region] = 0;", 1)?;
            replace(source, "                region_spikes[region] = 0;\n", "", 1)?;
        }
        "deferred-cuda" => {
            replace(source, cuda_count, "", 1)?;
            replace(source, "    unsigned region_spikes[Regions] = {};",
                "    static_assert(pack_cuda_spikes, \"deferred CUDA count requires CUDA spike packing\");
    unsigned region_spikes[Regions] = {};", 1)?;
            let write_bin = "        if (++bin_tick == full_shd::inference_bin_ticks) {";
            replace(
                source,
                write_bin,
                "        #pragma unroll
        for (int region = 0; region < Regions; ++region) {
            constexpr unsigned pairs_per_region = pairs / Regions;
            const unsigned first = region * pairs_per_region;
            const unsigned length = region + 1 == Regions ? pairs - first : pairs_per_region;
            const unsigned mask = ((1u << length) - 1u) << first;
            region_spikes[region] += __popc(packed_extra & (mask | (mask << 16)));
        }
        if (++bin_tick == full_shd::inference_bin_ticks) {",
                1,
            )?;
        }
        "deferred-half2" => {
            replace(source, cuda_count, "", 1)?;
            replace(source, tensor_count, "", 1)?;
            replace(
                source,
                "    unsigned region_spikes[Regions] = {};",
                "    static_assert(!pack_cuda_spikes && lattice_return_pairs == 0,
                  \"deferred FP16 count needs the individual CUDA spike fragments\");
    __half2 region_spikes[Regions] = {};",
                1,
            )?;
            let write_bin = "        if (++bin_tick == full_shd::inference_bin_ticks) {";
            replace(
                source,
                write_bin,
                "        #pragma unroll
        for (int region = 0; region < Regions; ++region) {
            constexpr unsigned span = tiles / Regions;
            __half2 emitted = region_spikes[region];
            #pragma unroll
            for (int m = 0; m < span; ++m) {
                const auto& tile = spikes[region * span + m];
                const __half2 total = __hadd2(unpack_half2(tile.b[0]), unpack_half2(tile.b[1]));
                emitted = __hadd2(emitted, total);
            }
            #pragma unroll
            for (int g = 0; g < pairs; ++g) {
                if (pair_region<Regions>(g) == region) emitted = __hadd2(emitted, extra_spikes[g]);
            }
            region_spikes[region] = emitted;
        }
        if (++bin_tick == full_shd::inference_bin_ticks) {",
                1,
            )?;
            replace(
                source,
                roi_sum,
                "                const auto emitted = region_spikes[region];
                const unsigned count = __reduce_add_sync(0xffffffffu,
                    __half2uint_rn(__low2half(emitted)) + __half2uint_rn(__high2half(emitted)));",
                1,
            )?;
            replace(
                source,
                "                region_spikes[region] = 0;",
                "                region_spikes[region] = __float2half2_rn(0.0f);",
                1,
            )?;
        }
        _ => return Err(io::Error::other(format!("unknown count mode {mode}"))),
    }
    if mod_bin {
        replace(
            source,
            "    unsigned bin_tick = 0;\n    uint32_t* bin_out = spike_counts + first_roi;\n",
            "",
            1,
        )?;
        replace(
            source,
            "        if (++bin_tick == full_shd::inference_bin_ticks) {",
            "        if ((tick + 1) % full_shd::inference_bin_ticks == 0) {
            uint32_t* bin_out = spike_counts + first_roi +
                size_t(tick / full_shd::inference_bin_ticks) * region_graph::roi_count;",
            1,
        )?;
        replace(
            source,
            "            bin_out += region_graph::roi_count;\n            bin_tick = 0;\n",
            "",
            1,
        )?;
    }
    Ok(())
}

mod transport_codegen;
mod episode_codegen;
fn main() -> io::Result<()> {
    let args: Vec<PathBuf> = env::args_os().skip(1).map(PathBuf::from).collect();
    let (original, output, mode) = match args.as_slice() {
        [original, output] => (original, output, None),
        [original, output, mode] => (original, output, Some(mode)),
        _ => {
            return Err(io::Error::other(
                "usage: instrument_inference REGION_DEVICE_CUH OUTPUT_CUH [COUNT_MODE]",
            ))
        }
    };
    let mut source = fs::read_to_string(original)?.replace("\r\n", "\n");
    replace(
        &mut source,
        "namespace region_snn {",
        "namespace region_snn_inference {\nusing namespace region_snn;",
        1,
    )?;
    replace(
        &mut source,
        "} // namespace region_snn",
        "} // namespace region_snn_inference",
        1,
    )?;
    replace(
        &mut source,
        "uint32_t* global_boxes, float* out_v, uint32_t* out_spikes,",
        "uint32_t* global_boxes, const __half* external, uint32_t* spike_counts,",
        1,
    )?;
    replace(
        &mut source,
        "float* voltage, uint32_t* spikes, unsigned ticks, int poll,",
        "const __half* external, uint32_t* spike_counts, unsigned ticks, int poll,",
        1,
    )?;
    replace(
        &mut source,
        "boxes,voltage,spikes,ticks,",
        "boxes,external,spike_counts,ticks,",
        5,
    )?;

    let state = "    // Keep one mailbox sample and one spike update per logical tick.";
    replace(
        &mut source,
        state,
        "    unsigned region_spikes[Regions] = {};
    unsigned bin_tick = 0;
    uint32_t* bin_out = spike_counts + first_roi;
    full_shd::PackedRegionDynamics region_parameters[Regions];
    half activity[Regions] = {};
    if constexpr (RegionalDynamics) {
        #pragma unroll
        for (int region = 0; region < Regions; ++region)
            region_parameters[region] = full_shd::inference_region_dynamics(first_roi + region);
    }
    // Keep one mailbox sample and one spike update per logical tick.",
        1,
    )?;

    let input = "        __half2 old_extra[pack_cuda_spikes || fuse_cuda_pairs ? 1 : pairs];";
    replace(&mut source, input, "        if constexpr (RegionalDynamics) {
            #pragma unroll
            for (int region = 0; region < Regions; ++region) {
#if !defined(SHD_INFERENCE_ADAPTATION_ABLATION) || !SHD_INFERENCE_ADAPTATION_ABLATION
                const unsigned count = Relay && count_mailboxes ? my_mask[region] : __popc(my_mask[region]);
#endif
                const auto params = region_parameters[region];
#if !defined(SHD_INFERENCE_ADAPTATION_ABLATION) || !SHD_INFERENCE_ADAPTATION_ABLATION
                activity[region] = full_shd::update_adaptation(activity[region], params.adapt_decay, count);
#endif
                const half drive = external ? external[size_t(tick) * region_graph::roi_count + first_roi + region]
                                            : __float2half_rn(0.f);
#if SHD_INFERENCE_ADAPTATION_ABLATION == 2
                current[region] = __half2half2(__hadd(__low2half(current[region]), drive));
#elif SHD_INFERENCE_ADAPTATION_ABLATION == 1
                current[region] = __half2half2(__hfma(params.incoming_gain, __low2half(current[region]), drive));
#else
                current[region] = __half2half2(full_shd::apply_regional_drive(params, __low2half(current[region]),
                                                                         drive, activity[region]));
#endif
            }
        } else if (external != nullptr) {
            #pragma unroll
            for (int region = 0; region < Regions; ++region) {
                const __half drive = external[size_t(tick) * region_graph::roi_count + first_roi + region];
                current[region] = __hadd2(current[region], __halves2half2(drive, drive));
            }
        }
        __half2 old_extra[pack_cuda_spikes || fuse_cuda_pairs ? 1 : pairs];", 1)?;

    let cuda_fire = "            const unsigned fired = __hge2_mask(v, one);";
    replace(
        &mut source,
        cuda_fire,
        "            const unsigned fired = __hge2_mask(v, one);
            region_spikes[region] += __popc(fired & 0x00010001u);",
        1,
    )?;
    let tensor_fire = "                    spikes[tile].b[p] = pack_half2(fired);";
    replace(
        &mut source,
        tensor_fire,
        "                    spikes[tile].b[p] = pack_half2(fired);
                    // The low bit of the FP16 exponent distinguishes 1.0 from 0.0 in each half.
                    region_spikes[region] += __popc(spikes[tile].b[p] & 0x04000400u);",
        1,
    )?;

    let output_start = "    }\n    #pragma unroll\n    for (int m = 0; m < tiles; ++m) {\n        #pragma unroll\n        for (int p = 0; p < 2; ++p) {\n            const size_t index = size_t(warp) * cells + 128 * m";
    let output_end = "template<bool Trace, bool Relay = false>\n__global__ void kernel";
    let start = source
        .find(output_start)
        .ok_or_else(|| io::Error::other("missing voltage export"))?;
    let stop = start
        + source[start..]
            .find(output_end)
            .ok_or_else(|| io::Error::other("missing kernel entry"))?;
    source.replace_range(
        start..stop,
        "        if (++bin_tick == full_shd::inference_bin_ticks) {
            #pragma unroll
            for (int region = 0; region < Regions; ++region) {
                const unsigned count = __reduce_add_sync(0xffffffffu, region_spikes[region]);
                if (lane == 0) bin_out[region] = count;
                region_spikes[region] = 0;
            }
            bin_out += region_graph::roi_count;
            bin_tick = 0;
        }
    }
}

",
    );
    if let Some(mode) = mode {
        variant(
            &mut source,
            mode.to_str()
                .ok_or_else(|| io::Error::other("invalid count mode text"))?,
        )?;
    }
    let access =
        "full_shd::ThresholdAccess Access, full_shd::LeakAccess Decay, bool RegionalDynamics";
    replace(
        &mut source,
        "bool SecondRow, bool Relay>",
        &format!("bool SecondRow, bool Relay, {access}>"),
        1,
    )?;
    replace(&mut source, "bool Relay = false>", "bool Relay = false, full_shd::ThresholdAccess Access = full_shd::ThresholdAccess::Fixed, full_shd::LeakAccess Decay = full_shd::LeakAccess::Fixed, bool RegionalDynamics = false>", 1)?;
    replace(&mut source, "unsigned* shared) {\n    using namespace fast_warp;",
            "unsigned* shared, const __half* packed_thresholds, const __half* packed_leaks) {\n    using namespace fast_warp;", 1)?;
    replace(&mut source, "const float* slab = weights + size_t(warp) * weight_stride;",
            "const full_shd::InferenceValues<Access> thresholds(packed_thresholds, warp);\n    const full_shd::InferenceValues<Decay> leaks(packed_leaks, warp);\n    using JointParameters = full_shd::JointModuleParameters<RegionalDynamics>;\n    const JointParameters joint_modules(warp);\n    const float* slab = weights + size_t(warp) * weight_stride;", 1)?;
    replace(&mut source, "uint32_t* counts, uint32_t* sweeps) {",
            "uint32_t* counts, uint32_t* sweeps, const __half* packed_thresholds, const __half* packed_leaks) {", 1)?;
    replace(
        &mut source,
        ",Relay>(weights,plan",
        ",Relay,Access,Decay,RegionalDynamics>(weights,plan",
        5,
    )?;
    replace(
        &mut source,
        "poll,counts,region_shared);",
        "poll,counts,region_shared,packed_thresholds,packed_leaks);",
        5,
    )?;
    replace(&mut source, "const unsigned fired = __hge2_mask(v, one);",
            "const __half2 cuda_cutoff = JointParameters::active ? cuda_values.threshold : thresholds.cuda_pair(g);\n            const unsigned fired = __hge2_mask(v, cuda_cutoff);", 1)?;
    replace(&mut source, "            extra_v[g] = unpack_half2(pack_half2(v) & ~fired);",
            "            if constexpr (RegionalDynamics)
                extra_v[g] = full_shd::reset_voltage(v, cuda_cutoff, region_parameters[region].reset_mix, fired);
            else extra_v[g] = unpack_half2(pack_half2(v) & ~fired);", 1)?;
    let tensor_loop = "                #pragma unroll\n                for (int p = 0; p < 2; ++p) {\n                    const __half2 input = __hadd2";
    replace(&mut source, tensor_loop, &format!("                const auto tile_values = joint_modules.tensor(tile);\n                const __half2 tile_threshold = JointParameters::active ? tile_values.threshold : thresholds.tensor(tile);\n                const __half2 tile_leak = JointParameters::active ? tile_values.leak : leaks.tensor(tile);\n{tensor_loop}"), 1)?;
    replace(&mut source, "const __half2 fired = __hge2(v, one);",
            "const unsigned mask = RegionalDynamics ? __hge2_mask(v, tile_threshold) : 0;
                    const __half2 fired = RegionalDynamics ? unpack_half2(mask & pack_half2(one)) : __hge2(v, tile_threshold);", 1)?;
    replace(&mut source, "                    voltage[tile][p] = __hfma2(__hneg2(v), fired, v);",
            "                    if constexpr (RegionalDynamics)
                        voltage[tile][p] = full_shd::reset_voltage(v, tile_threshold, region_parameters[region].reset_mix, mask);
                    else voltage[tile][p] = __hfma2(__hneg2(v), fired, v);", 1)?;
    replace(
        &mut source,
        "const __half2 v = __hfma2(leak, extra_v[g]",
        "const auto cuda_values = joint_modules.cuda_pair(g);\n            const __half2 v = __hfma2(JointParameters::active ? cuda_values.leak : leaks.cuda_pair(g), extra_v[g]",
        1,
    )?;
    replace(
        &mut source,
        "__hfma2(leak, voltage[tile][p]",
        "__hfma2(tile_leak, voltage[tile][p]",
        1,
    )?;
    replace(
        &mut source,
        "    const __half2 leak = __float2half2_rn(FAST_LIF_LEAK);\n",
        "",
        1,
    )?;
    transport_codegen::inject(&mut source)?;
    if let Ok(mode) = env::var("SHD_PORTAL_SPLIT") {
        // Inference intervention only. Keep both reductions warp-uniform.
        // Select the channel AFTER reduction, otherwise lane chooses a
        // source slot and every recipient still sees the same scalar.
        let selector = match mode.as_str() {
            "even" => "0u",
            "odd" => "1u",
            "split" => "(lane & 1u)",
            "swap" => "((lane & 1u) ^ 1u)",
            _ => return Err(io::Error::other("expected even, odd, split or swap")),
        };
        replace(&mut source, "constexpr bool count_mailboxes = HYBRID_REGION_COUNT_MAILBOXES != 0;",
            "constexpr bool count_mailboxes = false;", 1)?;
        let start = source.find("        const unsigned spikes_a = Relay").ok_or_else(||io::Error::other("missing packet counts"))?;
        let end = start + source[start..].find("        __half2 current[Regions];").ok_or_else(||io::Error::other("missing regional current"))?;
        let dual = format!(r#"
#if defined(SHD_EI) || defined(SHD_MAST_TOPOLOGY)
#error Portal split requires the ordinary unsigned route layout
#endif
        static_assert(portal_lanes == 30);
        constexpr unsigned even_bits = 0x15555555u;
        constexpr unsigned odd_bits = 0x2aaaaaaau;
        const unsigned even_a = 2u * __popc(raw_a & even_bits);
        const unsigned even_b = 2u * __popc(raw_b & even_bits);
        const unsigned odd_a = 2u * __popc(raw_a & odd_bits);
        const unsigned odd_b = 2u * __popc(raw_b & odd_bits);
        const auto split_reduce = [&](unsigned ma, unsigned mb) {{
            if (!Relay && period == 0) return 0u;
            const unsigned even = __reduce_add_sync(0xffffffffu, ma * even_a + mb * even_b);
            const unsigned odd = __reduce_add_sync(0xffffffffu, ma * odd_a + mb * odd_b);
            return {selector} ? odd : even;
        }};
        const unsigned packed_current = split_reduce(multiplier_a, multiplier_b);
"#);
        source.replace_range(start..end, &dual);
        replace(&mut source, "const unsigned count = !Relay && period == 0 ? 0 : __reduce_add_sync(0xffffffffu,\n                    ((route_a >> 20) & 1u) * spikes_a + ((route_b >> 20) & 1u) * spikes_b);",
            "const unsigned count = split_reduce((route_a >> 20) & 1u, (route_b >> 20) & 1u);", 1)?;
    }
    if std::env::var_os("SHD_SPIKE_IO").is_some() {
        // One word per lane per 16 half2 groups. Bits g and g+16 encode
        // the two cells. Keep every event, discard the first four input bins.
        replace(&mut source, "unsigned region_spikes[Regions] = {};", "", 1)?;
        replace(&mut source, "for (unsigned tick = 0; tick < ticks; ++tick) {",
            "for (unsigned tick = 0; tick < ticks; ++tick) {\n        unsigned event_lo=0, event_hi=0;", 1)?;
        replace(&mut source, "region_spikes[region] += fired & 0x00010001u;",
            "event_hi |= fired & (0x10001u << (8+g));",1)?;
        replace(&mut source, "region_spikes[region] += (spikes[tile].b[p] & 0x04000400u) >> 10;",
            "if(2*tile+p<16) event_lo |= mask & (0x10001u << ((2*tile+p)&15));
             else event_hi |= mask & (0x10001u << ((2*tile+p)&15));",1)?;
        let i=source.find("        if ((tick + 1) % full_shd::inference_bin_ticks == 0) {").ok_or_else(||io::Error::other("requires packed-mod"))?;
        let j=i+source[i..].find("\n        }\n    }\n}").ok_or_else(||io::Error::other("bin end"))?;
        source.replace_range(i..j,"        if (tick >= 8) {
            static_assert(cells==1920);
            const unsigned base=((tick-8)*gridDim.x*block_warps+warp)*64+lane;
            spike_counts[base]=event_lo;
            spike_counts[base+32]=event_hi;");
        if std::env::var_os("SHD_EPISODES").is_some(){
            episode_codegen::inject(&mut source)?;
        }
    }
    if std::env::var_os("SHD_BISTABLE").is_some() {
        for args in ["JointParameters::active ? cuda_values.leak : leaks.cuda_pair(g), extra_v[g]",
                     "tile_leak, voltage[tile][p]"] {
            replace(&mut source, &format!("__hfma2({args}"),
                    &format!("full_shd::membrane_step({args}"), 1)?;
        }
    }
    fs::write(output, source)
}
