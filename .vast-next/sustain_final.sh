#!/usr/bin/env bash
set -euo pipefail
cd /root/snn
root=$PWD
out="$root/run/out/sustain_final"
mkdir -p "$out"
exec > >(tee "$out/progress.log") 2>&1
export PATH="/usr/local/cuda/bin:${HOME}/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="$root/run/ring:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
while ! test -s sustain_v1cad.status; do sleep 3; done
stage setup
rundir="$root/run/sustained"
mkdir -p "$rundir"
base="$root/run/wide_winner/g12_w12mid_t4e12u5/libregion_snn.so"
sha256sum "$base" > "$out/build.SHA256"
variants=(original "$base")
cp sustain_final.sh "$out/"
cp run/out/wide_mid/g12.metrics.csv "$out/graph.csv"
for source in sustain_main sustain_fixed sustain_cadence sustain_v1cad; do
    cmp wide_mid/region_graph.hpp "$source/region_graph.hpp"
    cmp wide_mid/region_matched.hpp "$source/region_matched.hpp"
done
for name in "$@"; do
    lib="$root/run/opt/$name/libregion_snn.so"
    test -s "$lib"
    variants+=("$name" "$lib")
    sha256sum "$lib" >> "$out/build.SHA256"
done
nvidia-smi --query-gpu=name,uuid,driver_version,pci.bus_id,power.limit --format=csv > "$out/gpu.csv"
nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu --format=csv -lms 250 > "$out/telemetry.csv" &
telemetry=$!
trap 'kill "$telemetry" 2>/dev/null || true' EXIT
stage interleaved_300k
SNN_BENCH_TICKS=300000 run/sustain_sweep 21 17 0 "${variants[@]}" > "$out/seed17.csv" 2> "$out/seed17.log"
stage interleaved_3m
SNN_BENCH_TICKS=3000000 run/sustain_sweep 7 37 0 "${variants[@]}" > "$out/stress_seed37.csv" 2> "$out/stress_seed37.log"
stage delivery
for name in original "$@"; do
    lib="$root/run/opt/$name/libregion_snn.so"
    if [[ "$name" == original ]]; then lib="$base"; fi
    libdir=${lib%/*}
    for seed in 2 37; do
        LD_LIBRARY_PATH="$libdir:$LD_LIBRARY_PATH" run/desktop/region_snn --relay --poll 0 --ticks 300000 --samples 5 --seed "$seed" > "$out/$name.relay_seed$seed.csv" 2> "$out/$name.relay_seed$seed.log"
    done
done
winner=$(awk -F, 'FNR==1{next} $1!="original" && $11==$4 {pass[$1]++; if($2==3000000) stress[$1]=$9} END {for (x in pass) if(pass[x]==2) printf "%s,%f\n",x,stress[x]}' "$out/seed17.csv" "$out/stress_seed37.csv" | sort -t, -k2,2nr | head -1 | cut -d, -f1)
printf '%s\n' "$winner" > "$out/winner.txt"
if test -n "$winner"; then
    stage validate_winner
    cp "$root/run/opt/$winner/libregion_snn.so" "$rundir/libregion_snn.so"
    rustc --edition=2021 -O region_snn.rs -L "native=$rundir" -L "native=$root/run/ring" -l dylib=region_snn -l dylib=hybrid_ring \
        -C "link-arg=-Wl,-rpath,$rundir:$root/run/ring" -o "$rundir/region_snn"
    "$rundir/region_snn" --relay --check --ticks 256 > "$out/winner.trace.log" 2>&1
    for tool in memcheck synccheck; do
        timeout -k 5s 70s compute-sanitizer --tool "$tool" --error-exitcode=99 "$rundir/region_snn" --relay --poll 0 --ticks 1001 --samples 1 > "$out/winner.$tool.log" 2>&1
    done
    cuobjdump --dump-resource-usage "$rundir/libregion_snn.so" > "$out/winner.resource.log"
    sha256sum "$rundir/libregion_snn.so" "$rundir/region_snn" > "$out/winner.SHA256"
fi
stage done

