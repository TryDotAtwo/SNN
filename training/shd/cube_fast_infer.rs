//! Specialize the counts-only cube kernel. The trainer and the original
//! counts implementation keep their existing ABI and can use the same header.
use std::io;

pub fn inject(source: &mut String) -> io::Result<()> {
    let mut change = |before: &str, after: &str| crate::replace(source, before, after, 1);
    let flag = r#"
#if defined(SHD_CUBE_FAST_INFER) && SHD_CUBE_FAST_INFER && defined(SHD_CUBE_COUNTS) && SHD_CUBE_COUNTS && !defined(SHD_CUBE_TRAIN)
    constexpr bool cube_fast = RegionalDynamics && Continuous && !Fp32Weights;
#else
    constexpr bool cube_fast = false;
#endif
#if defined(SHD_CUBE_PACKED_CARRY) && SHD_CUBE_PACKED_CARRY && defined(SHD_CUBE_PATH) && SHD_CUBE_PATH
    constexpr bool cube_packed_carry = cube_fast;
#else
    constexpr bool cube_packed_carry = false;
#endif
#if defined(SHD_CUBE_LOCK25) && SHD_CUBE_LOCK25
    // native_forward checks the caller's actual carry mode before launch.
    if constexpr (cube_packed_carry) {
        carry.save_path = SHD_CUBE_LOCK25 == 1;
#if SHD_CUBE_LOCK25 == 2
        carry.previous_voltage = nullptr;
        carry.previous_spikes = nullptr;
#endif
    }
#endif
    const bool keep_state = Continuous && (!cube_fast || carry.saving_path());"#;
    for anchor in [
        "    using namespace fast_warp;",
        "    extern __shared__ __align__(16) unsigned region_shared[];",
    ] {
        change(anchor, &format!("{anchor}{flag}"))?;
    }

    // Check the inference ABI once. No per-step tracing (including publication
    // numbering), voltage history or adaptation history. Only the final
    // state is needed to continue down a selected branch of the beam.
    change(
        "const bool trace_transport = RegionalDynamics && full_shd::transport_tracing(transport);",
        "const bool trace_transport = !cube_fast && RegionalDynamics && full_shd::transport_tracing(transport);",
    )?;
    change(
        "ticks != 25 || carry.resuming() || dynamics_tape.enabled() || trace_transport",
        "ticks != 25 || (carry.resuming() && !carry.saving_path()) || dynamics_tape.enabled() || full_shd::transport_tracing(transport)",
    )?;
    change(
        "if (lane == 0 && dynamics_tape.enabled())",
        "if (!cube_fast && lane == 0 && dynamics_tape.enabled())",
    )?;
    change(
        "static_assert(Relay && RegionalDynamics);\n        if (carry.resuming())",
        "static_assert(Relay && RegionalDynamics);\n        if (keep_state && carry.resuming())",
    )?;
    // Narrow the local loop only after checking the 25-frame ABI. This also
    // makes Trace's last-tick condition use the actual end of the event.
    change(
        "    // Keep one mailbox sample and one spike update per logical tick.",
        r#"    if constexpr (cube_fast) {
#if defined(SHD_CUBE_LOCK25) && SHD_CUBE_LOCK25
        ticks = 25u;
#elif defined(SHD_CUBE_PATH) && SHD_CUBE_PATH && defined(SHD_CUBE_COUNTS) && SHD_CUBE_COUNTS
        ticks = carry.event_ticks;
#else
        ticks = full_shd::cube_prefix;
#endif
    }
    // Keep one mailbox sample and one spike update per logical tick."#,
    )?;
    change(
        "(tick == 9 || tick == 24)",
        "(tick == 9 || tick + 1 == (cube_fast ? ticks : 25u))",
    )?;

    // PATH can have a distinct opening pulse. Its two later pulses are
    // identical. SHIFT permits distinct values for all three pulses.
    change(
        "    half activity[Regions] = {};",
        r#"    half activity[Regions] = {};
    half cube_pulse[Regions] = {};
#if defined(SHD_CUBE_SHIFT) && SHD_CUBE_SHIFT
    __half2 cube_later[Regions] = {};
#elif defined(SHD_CUBE_PATH) && SHD_CUBE_PATH && !defined(SHD_CUBE_LOCK25)
    half cube_later[Regions] = {};
#endif
    if constexpr (cube_fast) {
        #pragma unroll
        for (int region = 0; region < Regions; ++region) {
            cube_pulse[region] = external ? external[first_roi + region] : __float2half_rn(0.f);
#if defined(SHD_CUBE_SHIFT) && SHD_CUBE_SHIFT
            if (external) {
                const int r = first_roi + region;
                cube_later[region] = __halves2half2(
                    external[10 * region_graph::roi_count + r],
                    external[20 * region_graph::roi_count + r]);
            }
#elif defined(SHD_CUBE_PATH) && SHD_CUBE_PATH && !defined(SHD_CUBE_LOCK25)
            if (external) cube_later[region] = external[10 * region_graph::roi_count + first_roi + region];
#endif
        }
    }"#,
    )?;
    change(
        "const half drive = external ? external[offset] : __float2half_rn(0.f);",
        r#"const half drive = cube_fast
#if defined(SHD_CUBE_SHIFT) && SHD_CUBE_SHIFT
                    ? (tick == 0 ? cube_pulse[region]
                        : tick == 10 ? __low2half(cube_later[region])
                        : tick == 20 ? __high2half(cube_later[region]) : __float2half_rn(0.f))
#elif defined(SHD_CUBE_PATH) && SHD_CUBE_PATH && !defined(SHD_CUBE_LOCK25)
                    ? (tick == 0 ? cube_pulse[region]
                        : (tick == 10 || tick == 20) ? cube_later[region] : __float2half_rn(0.f))
#else
                    ? ((tick == 0 || tick == 10 || tick == 20) ? cube_pulse[region] : __float2half_rn(0.f))
#endif
                    : (external ? external[offset] : __float2half_rn(0.f));"#,
    )?;

    // Keep separate mailboxes and output offsets for each blockIdx.y. A
    // one-shot trajectory has no later chunk, so the relay can exit after
    // its normal done poll, without saving the mirrors or a final barrier.
    change(
        "carry.relay += size_t(i) * blocks * relay_carry_words;",
        "if (keep_state) carry.relay += size_t(i) * blocks * relay_carry_words;",
    )?;
    change(
        "if constexpr (Continuous) saved_relay =",
        "if (keep_state) saved_relay =",
    )?;
    change(
        "mailboxes[slot] = Continuous && carry.resuming()",
        "mailboxes[slot] = keep_state && carry.resuming()",
    )?;
    change(
        "if constexpr (!Continuous) return;",
        "if (!keep_state) return;",
    )?;
    change(
        "if constexpr (Continuous) {\n        // A chunk ends",
        "if (keep_state) {\n        // A chunk ends",
    )
}
