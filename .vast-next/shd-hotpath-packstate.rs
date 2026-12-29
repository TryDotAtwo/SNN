use std::{env, fs, io};

fn replace_one(source: &mut String, old: &str, new: &str) -> io::Result<()> {
    if source.matches(old).count() != 1 {
        return Err(io::Error::other(format!("unexpected prefetch source around {old:?}")));
    }
    *source = source.replacen(old, new, 1);
    Ok(())
}

fn main() -> io::Result<()> {
    let mut args = env::args_os().skip(1);
    let usage = || io::Error::other("usage: shd-hotpath-packstate INPUT OUTPUT [reload-dynamics|outline|activity|bias-cache]");
    let input = args.next().ok_or_else(usage)?;
    let output = args.next().ok_or_else(usage)?;
    let mode = args.next();
    if args.next().is_some() {
        return Err(usage());
    }
    let mut source = fs::read_to_string(input)?;
    match mode.as_ref().and_then(|value| value.to_str()) {
        None if mode.is_none() => pack_prefetch(&mut source)?,
        Some("reload-dynamics") => reload_dynamics(&mut source)?,
        Some("outline") => replace_one(
            &mut source,
            "__device__ __forceinline__ void update(",
            "__device__ __noinline__ void update(",
        )?,
        Some("activity") => pack_activity(&mut source)?,
        Some("bias-cache") => cache_bias(&mut source)?,
        _ => return Err(usage()),
    }
    fs::write(output, source)
}

fn pack_activity(source: &mut String) -> io::Result<()> {
    replace_one(source, "    half activity[Regions] = {};", "    unsigned activity[(Regions + 1) / 2] = {};")?;
    replace_one(
        source,
        "                activity[region] = full_shd::update_adaptation(activity[region], params.adapt_decay, count);",
        "                const unsigned shift = 16 * (region % 2);
                const unsigned old_word = activity[region / 2];
                const half next_activity = full_shd::update_adaptation(
                    __ushort_as_half(old_word >> shift), params.adapt_decay, count);
                activity[region / 2] = (old_word & ~(0xffffu << shift)) |
                    (unsigned(__half_as_ushort(next_activity)) << shift);",
    )?;
    replace_one(source, "drive, activity[region]));", "drive, next_activity));")
}

fn cache_bias(source: &mut String) -> io::Result<()> {
    replace_one(
        source,
        "constexpr unsigned shared_parameter_words = block_threads * (shared_edges + tiles * shared_tile_words);",
        "constexpr unsigned bias_cache_start = block_threads * (shared_edges + tiles * shared_tile_words);
constexpr unsigned shared_parameter_words = bias_cache_start + 3 * block_threads;
static_assert(!shared_tensor_bias);",
    )?;
    replace_one(
        source,
        "    [[maybe_unused]] SpikeTile bias[tiles];",
        "    [[maybe_unused]] SpikeTile bias[tiles];
    volatile unsigned* compact_bias = shared + bias_cache_start + threadIdx.x;",
    )?;
    let bias = "                bias[m].b[p] = pack_half2(__floats2half2_rn(tensor_bias[i], tensor_bias[i + 32]));";
    replace_one(
        source,
        bias,
        &format!("{bias}\n                const int slot = 2 * m + p;\n                if (slot < 3) compact_bias[slot * block_threads] = bias[m].b[p];"),
    )?;
    replace_one(
        source,
        "            if constexpr (!shared_tensor_bias) drive = bias[tile];",
        "            if (tile == 0) {
                drive.b[0] = compact_bias[0];
                drive.b[1] = compact_bias[block_threads];
            } else if (tile == 1) {
                drive.b[0] = compact_bias[2 * block_threads];
                drive.b[1] = bias[1].b[1];
            } else {
                drive = bias[tile];
            }",
    )
}

fn pack_prefetch(source: &mut String) -> io::Result<()> {
    replace_one(
        source,
        "    half activity[Regions] = {};\n",
        "#if defined(SHD_INFERENCE_ADAPTATION_ABLATION) && SHD_INFERENCE_ADAPTATION_ABLATION
#error Packed prefetch state needs the adaptation update
#endif
",
    )?;
    replace_one(
        source,
        "    half next_drive[Regions];",
        "    // The low half carries activity and the high half carries prefetched input.\n    unsigned regional_state[Regions];",
    )?;
    replace_one(
        source,
        "            next_drive[region] = auditory[region] ? external[first_roi + region] : __float2half_rn(0.f);",
        "            regional_state[region] = pack_half2(__halves2half2(__float2half_rn(0.f),\n                auditory[region] ? external[first_roi + region] : __float2half_rn(0.f)));",
    )?;
    replace_one(
        source,
        "                activity[region] = full_shd::update_adaptation(activity[region], params.adapt_decay, count);",
        "                const auto prior = unpack_half2(regional_state[region]);\n                const half next_activity = full_shd::update_adaptation(__low2half(prior), params.adapt_decay, count);",
    )?;
    replace_one(
        source,
        "                const half drive = next_drive[region];\n                if (auditory[region] && tick + 1 < ticks)\n                    next_drive[region] = external[size_t(tick + 1) * region_graph::roi_count + first_roi + region];",
        "                const half drive = __high2half(prior);
                const half following = auditory[region] && tick + 1 < ticks
                    ? external[size_t(tick + 1) * region_graph::roi_count + first_roi + region]
                    : drive;
                // Keep the two recurrent half values in one live register across the neuron updates.
                asm volatile(\"mov.b32 %0, {%1, %2};\" : \"=r\"(regional_state[region])
                             : \"h\"(__half_as_ushort(next_activity)), \"h\"(__half_as_ushort(following)));",
    )?;
    replace_one(source, "drive, activity[region]));", "drive, next_activity));")
}

fn reload_dynamics(source: &mut String) -> io::Result<()> {
    replace_one(
        source,
        "    full_shd::PackedRegionDynamics region_parameters[Regions];",
        "    half region_reset_mix[Regions];",
    )?;
    replace_one(
        source,
        "            region_parameters[region] = full_shd::inference_region_dynamics(first_roi + region);",
        "            region_reset_mix[region] = full_shd::inference_region_dynamics(first_roi + region).reset_mix;",
    )?;
    replace_one(
        source,
        "                const auto params = region_parameters[region];",
        "                // Only reset_mix is needed throughout the neuron loop.
                const unsigned address = static_cast<unsigned>(__cvta_generic_to_constant(
                    full_shd::regional_dynamics_bank + first_roi + region));
                unsigned x, y;
                asm volatile(\"{ .reg .u64 row; ld.const.u64 row, [%2]; mov.b64 {%0, %1}, row; }\"
                             : \"=r\"(x), \"=r\"(y) : \"r\"(address) : \"memory\");
                const full_shd::PackedRegionDynamics params{
                    __ushort_as_half(x), __ushort_as_half(x >> 16),
                    __ushort_as_half(y), __ushort_as_half(y >> 16)};",
    )?;
    const OLD: &str = "region_parameters[region].reset_mix";
    if source.matches(OLD).count() != 2 {
        return Err(io::Error::other("expected separate CUDA and Tensor resets"));
    }
    *source = source.replace(OLD, "region_reset_mix[region]");
    Ok(())
}
