//! Keep the training tape and the inference kernel on the same route lattice.
use std::io;

pub fn inject(source: &mut String) -> io::Result<()> {
    let wide = "    constexpr bool wide_current = Relay && pack_current == 2 && Regions <= 2;";
    let err = || io::Error::new(io::ErrorKind::InvalidData, "unexpected packed current layout");
    if source.matches(wide).count() != 1 { return Err(err()); }
    *source = source.replace(wide, r#"#if SHD_ROUTE_SCALE == 64
    constexpr bool fine_current = RegionalDynamics;
#else
    constexpr bool fine_current = false;
#endif
    constexpr bool wide_current = fine_current || (Relay && pack_current == 2 && Regions <= 2);"#);
    let start = source.find("        if constexpr (Relay && pack_current) {").ok_or_else(err)?;
    let end = start + source[start..].find("        if constexpr (RegionalDynamics) {").ok_or_else(err)?;
    source.insert_str(end, "        }\n");
    source.insert_str(start, r#"        if constexpr (fine_current) {
#ifdef SHD_EI
            // Signed sums must not borrow bits from the neighboring region.
            const auto sign_for=[&](unsigned route){
                unsigned source=((route>>21)&1023u)+((route&remote_flag)?0u:plan[2]);
                return full_shd::ei_edge_sign(source,plan);
            };
            const int sa=int(spikes_a)*sign_for(route_a),sb=int(spikes_b)*sign_for(route_b);
            #pragma unroll
            for(int r=0;r<Regions;r++){
                const unsigned mask=r==2?1u:1023u;
                int sum=__reduce_add_sync(0xffffffffu,int((route_a>>(10*r))&mask)*sa+int((route_b>>(10*r))&mask)*sb);
                current[r]=__float2half2_rn(float(sum)*(r==2?scale:scale/64.f));
            }
#else
            // 34 * 64 * 30 = 65280. No carry into the neighboring half.
            static_assert(Regions <= 3 && portal_lanes <= 30);
            #pragma unroll
            for (int region = 0; region < (Regions < 2 ? 1 : 2); ++region) {
                const unsigned count = (packed_current >> (16 * region)) & 65535u;
                current[region] = __float2half2_rn(float(count) * (scale / 64.f));
                if constexpr (Trace)
                    if (lane == 0 && tick + 1 == ticks) final_current[first_roi + region] = count;
            }
            if constexpr (Regions == 3) {
                // The third field is binary. Use quarter units for weak remote edges.
#ifdef SHD_MAST_TOPOLOGY
                const unsigned count = __reduce_add_sync(0xffffffffu,
                    ((route_a >> 20) & 1u) * (route_a & remote_flag ? 1u : 4u) * spikes_a +
                    ((route_b >> 20) & 1u) * (route_b & remote_flag ? 1u : 4u) * spikes_b);
                current[2] = __float2half2_rn(float(count) * (scale*.25f));
#else
                const unsigned count = !Relay && period == 0 ? 0 : __reduce_add_sync(0xffffffffu,
                    ((route_a >> 20) & 1u) * spikes_a + ((route_b >> 20) & 1u) * spikes_b);
                current[2] = __float2half2_rn(float(count) * scale);
#endif
                if constexpr (Trace)
                    if (lane == 0 && tick + 1 == ticks) final_current[first_roi + 2] = count;
            }
#endif
        } else {
"#);
    Ok(())
}
