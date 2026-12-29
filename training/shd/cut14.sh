set -eu
for f in "$1"/region_{training,inference}_device.cuh;do
 grep -q 'sum = __hfma2(weight, unpack_half2(source.b' "$f"
 sed -i '
 s/for (int e = 0; e < inputs; ++e)/for (int e = 0; e < 0; ++e)/g
 s/if constexpr (vector == 1)/if constexpr (false)/g
 s/if constexpr (vector == 2)/if constexpr (false)/g
 s/if constexpr (Relay \&\& lattice_return_pairs)/if constexpr (false)/g
 s/^ *drive.b\[slot % 2\] = pack_half2(__hfma2(extra_return\[g\], previous, dst));/                            (void)0;/
 s/^ *sum = add_float_synapse(sum, return_weights.*;/                            (void)0;/
 ' "$f"
 grep -q 'e < 0;' "$f"
done
