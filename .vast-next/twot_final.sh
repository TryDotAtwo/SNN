#!/usr/bin/env bash
set -euo pipefail
cd /root/snn
root=$PWD
out="$root/run/out/twot_final"
mkdir -p "$out"
exec > >(tee "$out/progress.log") 2>&1
export PATH="/usr/local/cuda/bin:${HOME}/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="$root/run/ring:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
stage wait_for_physical_split
while ! test -s twot_split_recovered.status; do sleep 2; done
cp "$0" "$out/"
base="$root/run/opt/sustain_fix1_4wait64/libregion_snn.so"
standard="$root/run/opt/twot_mat_pack2_sched/libregion_snn.so"
secondary="$root/run/opt/twot_mat_pack2_sched_idle96/libregion_snn.so"
variants=(baseline "$base" twot_mat_pack2_sched "$standard" twot_mat_pack2_sched_idle96 "$secondary")
split=$(awk -F, 'FNR>1 && $1 ~ /^twot_split/ {sum[$1]+=$9;n[$1]++} END {for(a in n) if (n[a]==3) print sum[a]/n[a],a}' run/out/twot_split/seed{1,2,37}.csv | sort -nr | head -1 | cut -d' ' -f2 || true)
if test -n "$split"; then
    variants+=("$split" "$root/run/opt/$split/libregion_snn.so")
fi
nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu --format=csv -lms 250 > "$out/telemetry.csv" &
telemetry=$!
trap 'kill "$telemetry" 2>/dev/null || true' EXIT
stage stress
SNN_BENCH_TICKS=3000000 run/twot_sweep 7 37 0 "${variants[@]}" > "$out/stress_seed37.csv" 2> "$out/stress_seed37.log"
best=$(tail -n +2 "$out/stress_seed37.csv" | sort -t, -k9,9nr | head -1 | cut -d, -f1)
for ((i=0;i<${#variants[@]};i+=2)); do
    if [[ "${variants[i]}" == "$best" ]]; then
        origin="${variants[i+1]}"
        break
    fi
done
stage build_rust_runner
rundir="$root/run/opt/$best"
rustc --edition=2021 -O "$root/region_snn.rs" -L "native=$rundir" -L "native=$root/run/ring" -l dylib=region_snn -l dylib=hybrid_ring \
    -C "link-arg=-Wl,-rpath,$rundir:$root/run/ring" -o "$rundir/region_snn"
sha256sum "$origin" "$rundir/region_snn" > "$out/winner.SHA256"
printf '%s\n' "$best" > "$out/winner.txt"
stage check
"$rundir/region_snn" --relay --check --ticks 256 > "$out/winner.check.log" 2>&1
for test in memcheck synccheck; do
    compute-sanitizer --tool "$test" --error-exitcode=99 "$rundir/region_snn" --relay --poll 0 --ticks 1001 --samples 1 --seed 37 \
       > "$out/winner.$test.log" 2>&1
done
stage delivery
for name in sustain_fix1_4wait64 "$best"; do
    LD_LIBRARY_PATH="$root/run/opt/$name:$LD_LIBRARY_PATH" "$rundir/region_snn" --relay --poll 0 --ticks 300000 --samples 5 --seed 37 \
       > "$out/$name.relay.csv" 2> "$out/$name.relay.log"
done
stage done

