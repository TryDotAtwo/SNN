#!/usr/bin/env bash
set -euo pipefail
cd /root/snn
root=$PWD
out="$root/run/out/inside_final"
mkdir -p "$out"
exec > >(tee "$out/progress.log") 2>&1
export PATH="/usr/local/cuda/bin:${HOME}/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="$root/run/ring:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
stage wait_for_combinations
while ! test -s inside_combo.status; do sleep 3; done
cp "$0" "$out/"
cp run/out/sustain_final/graph.csv "$out/"
prior=twot_mat_pack2_sched
fold=inside_bias_sched_p4
tuned=inside_tune_sched_p4m2
variants=()
for name in "$prior" "$fold" "$tuned"; do
    variants+=("$name" "$root/run/opt/$name/libregion_snn.so")
done
combo=$(
awk -F, -v base="$fold" 'FNR>1 && $1!="baseline" && $1!=base {sum[$1]+=$9;n[$1]++}
    FNR>1 && $1==base {bases+=$9;c++}
    END{for(a in n) if(c==2 && n[a]==2 && sum[a]/bases>=1.002) print sum[a]/n[a],a}' \
    run/out/inside_combo/seed{2,37}.csv | sort -nr | head -2 | cut -d' ' -f2 || true
)
for name in $combo; do
    variants+=("$name" "$root/run/opt/$name/libregion_snn.so")
done
nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu --format=csv -lms 250 > "$out/telemetry.csv" &
telemetry=$!
trap 'kill "$telemetry" 2>/dev/null || true' EXIT
stage long
SNN_BENCH_TICKS=3000000 run/inside_bias_sweep 7 37 0 "${variants[@]}" > "$out/stress_seed37.csv" 2> "$out/stress_seed37.log"
best=$(tail -n +2 "$out/stress_seed37.csv" | sort -t, -k9,9nr | head -1 | cut -d, -f1)
printf '%s\n' "$best" > "$out/winner.txt"
if awk -F, -v best="$best" '$1==best && $9>=2{found=1} END{exit !found}' "$out/stress_seed37.csv"; then
    stage acceptance_second_seed
    SNN_BENCH_TICKS=3000000 run/inside_bias_sweep 7 65537 0 "$prior" "$root/run/opt/$prior/libregion_snn.so" \
       "$best" "$root/run/opt/$best/libregion_snn.so" > "$out/stress_seed65537.csv" 2> "$out/stress_seed65537.log"
fi
stage correctness
rundir="$root/run/opt/$best"
rustc --edition=2021 -O "$root/region_snn.rs" -L "native=$rundir" -L "native=$root/run/ring" -l dylib=region_snn -l dylib=hybrid_ring \
    -C "link-arg=-Wl,-rpath,$rundir:$root/run/ring" -o "$rundir/region_snn"
sha256sum "$rundir/libregion_snn.so" "$rundir/region_snn" > "$out/winner.SHA256"
SNN_BENCH_TICKS=1024 run/inside_bias_sweep 1 1 1 "$prior" "$root/run/opt/$prior/libregion_snn.so" \
    "$best" "$rundir/libregion_snn.so" > "$out/winner.frozen.csv" 2> "$out/winner.frozen.log"
"$rundir/region_snn" --relay --check --ticks 256 > "$out/winner.marker.log" 2>&1
for check in memcheck synccheck; do
    compute-sanitizer --tool "$check" --error-exitcode=99 "$rundir/region_snn" --relay --poll 0 --ticks 1001 --samples 1 --seed 37 \
       > "$out/winner.$check.log" 2>&1
done
stage delivery
for name in "$prior" "$best"; do
    if test -s "$out/$name.relay.csv"; then continue; fi
    LD_LIBRARY_PATH="$root/run/opt/$name:$LD_LIBRARY_PATH" "$rundir/region_snn" --relay --exchange-controls --poll 0 --ticks 300000 --samples 7 --seed 37 \
       > "$out/$name.relay.csv" 2> "$out/$name.relay.log"
done
stage done

