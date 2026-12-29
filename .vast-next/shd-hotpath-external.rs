use std::{env, fs, io};

fn replace_one(source: &mut String, old: &str, new: &str) -> io::Result<()> {
    if source.matches(old).count() != 1 {
        return Err(io::Error::other(format!("unexpected inference source around {old:?}")));
    }
    *source = source.replacen(old, new, 1);
    Ok(())
}

const LOOP: &str = "    // Keep one mailbox sample and one spike update per logical tick.";
const DENSE_DRIVE: &str = "                const half drive = external ? external[size_t(tick) * region_graph::roi_count + first_roi + region]
                                            : __float2half_rn(0.f);";

fn pack_auditory_pairs(source: &mut String) -> io::Result<()> {
    replace_one(
        source,
        LOOP,
        &format!(
            "    // Matches make_stream_auditory_pairs: [tick pair][auditory band].
    static_assert(SHD_AUDITORY_PAIR_STREAM == 1);
    constexpr unsigned auditory_bands = 140;
    static_assert(region_graph::roi_count == 998 && Regions <= 3);
    static_assert(region_graph::roi_count / auditory_bands >= Regions);
    unsigned auditory_region = Regions;
    unsigned auditory_band = 0;
    const auto* auditory_pairs = reinterpret_cast<const half2*>(external);
    unsigned auditory_word = 0;
    if constexpr (RegionalDynamics) {{
        if (external != nullptr) {{
            #pragma unroll
            for (int region = 0; region < Regions; ++region) {{
                const unsigned roi = first_roi + region;
                const unsigned band =
                    (roi * auditory_bands + region_graph::roi_count - 1) / region_graph::roi_count;
                if (band < auditory_bands && band * region_graph::roi_count / auditory_bands == roi) {{
                    auditory_region = region;
                    auditory_band = band;
                }}
            }}
            if (auditory_region < Regions)
                auditory_word = pack_half2(auditory_pairs[auditory_band]);
        }}
    }}
{LOOP}"
        ),
    )?;
    const REGION_LOOP: &str = "        if constexpr (RegionalDynamics) {
            #pragma unroll
            for (int region = 0; region < Regions; ++region) {";
    replace_one(
        source,
        REGION_LOOP,
        "        if constexpr (RegionalDynamics) {
            const unsigned odd = tick & 1u;
            const half auditory_drive = __ushort_as_half(auditory_word >> (odd * 16));
            if (odd && tick + 1 < ticks && auditory_region < Regions)
                auditory_word = pack_half2(auditory_pairs[(size_t(tick / 2) + 1) * auditory_bands + auditory_band]);
            #pragma unroll
            for (int region = 0; region < Regions; ++region) {",
    )?;
    replace_one(
        source,
        DENSE_DRIVE,
        "                const half drive = region == auditory_region ? auditory_drive : __float2half_rn(0.f);",
    )
}

fn main() -> io::Result<()> {
    let mut args = env::args_os().skip(1);
    let usage = || io::Error::other("usage: shd-hotpath-external INPUT OUTPUT guard|prefetch|pair");
    let input = args.next().ok_or_else(usage)?;
    let output = args.next().ok_or_else(usage)?;
    let mode = args.next().ok_or_else(usage)?;
    if args.next().is_some() || !matches!(mode.to_str(), Some("guard" | "prefetch" | "pair")) {
        return Err(usage());
    }
    let prefetch = mode == "prefetch";
    let mut source = fs::read_to_string(input)?;
    if mode == "pair" {
        pack_auditory_pairs(&mut source)?;
        return fs::write(output, source);
    }

    let zero_gate = "
    // This benchmark consumes the dense SHD stream from frame_current:
    // entry (tick, roi) is +0 for every ROI with no mapped auditory band.
    constexpr unsigned auditory_bands = 140;
    static_assert(region_graph::roi_count == 998);
    bool auditory[Regions];
    if constexpr (RegionalDynamics) {
        #pragma unroll
        for (int region = 0; region < Regions; ++region) {
            const unsigned roi = first_roi + region;
            const unsigned band =
                (roi * auditory_bands + region_graph::roi_count - 1) / region_graph::roi_count;
            auditory[region] = external != nullptr && band < auditory_bands &&
                band * region_graph::roi_count / auditory_bands == roi;
        }
    }";
    let initial_prefetch = "
    half next_drive[Regions];
    if constexpr (RegionalDynamics) {
        #pragma unroll
        for (int region = 0; region < Regions; ++region)
            next_drive[region] = auditory[region] ? external[first_roi + region] : __float2half_rn(0.f);
    }";
    let setup = if prefetch { format!("{zero_gate}{initial_prefetch}\n{LOOP}") }
        else { format!("{zero_gate}\n{LOOP}") };
    replace_one(&mut source, LOOP, &setup)?;

    let read = if prefetch {
        "                const half drive = next_drive[region];
                if (auditory[region] && tick + 1 < ticks)
                    next_drive[region] = external[size_t(tick + 1) * region_graph::roi_count + first_roi + region];"
    } else {
        "                const half drive = auditory[region]
                    ? external[size_t(tick) * region_graph::roi_count + first_roi + region]
                    : __float2half_rn(0.f);"
    };
    replace_one(&mut source, DENSE_DRIVE, read)?;
    fs::write(output, source)
}
