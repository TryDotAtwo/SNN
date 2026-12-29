#!/usr/bin/env bash
set -euo pipefail
cd /root/snn
root=$PWD
out="$root/run/out/twot_closeout"
mkdir -p "$out"
exec > >(tee "$out/progress.log") 2>&1
export PATH="/usr/local/cuda/bin:${HOME}/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="$root/run/ring:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
stage wait_for_structural
while ! test -s twot_structural.status; do sleep 3; done
cp "$0" "$out/"
prior=twot_mat_pack2_sched
variants=("$prior" "$root/run/opt/$prior/libregion_snn.so")
fastest=$(
awk -F, 'FNR>1 && $1!="baseline" && $1!="twot_mat_pack2_sched" {sum[$1]+=$9;n[$1]++}
    FNR>1 && $1=="twot_mat_pack2_sched" {bases+= $9; c++}
    END{for(a in n) if(c==2 && n[a]==2 && sum[a]/bases>=0.995) print sum[a]/n[a],a}' \
    run/out/twot_structural/seed{2,37}.csv | sort -nr | head -2 | cut -d' ' -f2 || true
)
for name in $fastest twot_pr_sched_idle128; do
    variants+=("$name" "$root/run/opt/$name/libregion_snn.so")
done
nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu --format=csv -lms 250 > "$out/telemetry.csv" &
telemetry=$!
trap 'kill "$telemetry" 2>/dev/null || true' EXIT
stage stress
SNN_BENCH_TICKS=3000000 run/twot_structural_sweep 7 37 0 "${variants[@]}" > "$out/stress_seed37.csv" 2> "$out/stress_seed37.log"
best=$(tail -n +2 "$out/stress_seed37.csv" | sort -t, -k9,9nr | head -1 | cut -d, -f1)
printf '%s\n' "$best" > "$out/fastest.txt"
launcher="$root/run/opt/$prior/region_snn"
for name in "$prior" "$best"; do
   if test -s "$out/$name.relay.csv"; then continue; fi
   stage "delivery_$name"
   LD_LIBRARY_PATH="$root/run/opt/$name:$LD_LIBRARY_PATH" "$launcher" --relay --exchange-controls --poll 0 --ticks 300000 --samples 7 --seed 37 \
       > "$out/$name.relay.csv" 2> "$out/$name.relay.log"
done
if [[ "$best" != "$prior" ]]; then
    stage candidate_check
    candidate="$root/run/opt/$best"
    rustc --edition=2021 -O "$root/region_snn.rs" -L "native=$candidate" -L "native=$root/run/ring" -l dylib=region_snn -l dylib=hybrid_ring \
       -C "link-arg=-Wl,-rpath,$candidate:$root/run/ring" -o "$candidate/region_snn"
    "$candidate/region_snn" --relay --check --ticks 256 > "$out/$best.check.log" 2>&1
    sha256sum "$candidate/libregion_snn.so" "$candidate/region_snn" > "$out/$best.SHA256"
    for check in memcheck synccheck; do
        compute-sanitizer --tool "$check" --error-exitcode=99 "$candidate/region_snn" --relay --poll 0 --ticks 1001 --samples 1 --seed 37 \
            > "$out/$best.$check.log" 2>&1
    done
fi
stage done

