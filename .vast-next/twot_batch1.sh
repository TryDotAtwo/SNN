#!/usr/bin/env bash
set -euo pipefail
cd /root/snn
root=$PWD
out="$root/run/out/twot_batch1"
mkdir -p "$out"
exec > >(tee "$out/progress.log") 2>&1
export PATH="/usr/local/cuda/bin:${HOME}/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="$root/run/ring:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
stage verify_sources
sha256sum --quiet -c twot_batch1.SHA256
cp twot_batch1.SHA256 twot_batch1.sh "$out/"
base="$root/run/opt/sustain_fix1_4wait64/libregion_snn.so"
direct="$root/run/wide/midg12/direct.o"
sha256sum "$base" "$direct" > "$out/controls.SHA256"
g++ -O3 -std=c++17 twot_sched/sweep_long.cpp -ldl -o run/twot_sweep
flags=(-O3 -std=c++17 -lineinfo -arch=sm_86 -Xcompiler=-fPIC -Xptxas=-v --maxrregcount=128
       -DHYBRID_REGION_RESIDENT_CTAS=46 -DHYBRID_REGION_COMPUTE_WARPS=12 -DHYBRID_REGION_CAPACITY_GROUPS=12
       -DHYBRID_REGION_MAILBOX_STRIDE_WORDS=1 -DHYBRID_REGION_SHARED_TENSOR_WORDS=4
       -DHYBRID_REGION_SHARED_EDGE_WORDS=12 -DHYBRID_REGION_SHARED_TENSOR_BIAS=0
       -DHYBRID_REGION_RELAY_FORWARD_OUTPUT=1 -DHYBRID_REGION_RELAY_FINISH_PERIOD=4
       -DHYBRID_REGION_FUSE_CUDA_PAIRS=1 -I"$root")
mkdir -p run/twot
declare -A host_jobs=()
for topology in 1 2 3; do
    nvcc "${flags[@]}" -DHYBRID_REGION_SCHEDULER_LAYOUT="$topology" -c twot_sched/region_snn.cu \
        -o "run/twot/direct$topology.o" > "$out/direct$topology.log" 2>&1 &
    host_jobs[$topology]=$!
done
names=()
jobs=()
queue() {
    local name=$1 src=$2 topology=$3 counts=$4 prefetch=$5 unroll=$6 early=$7 vector=$8 idle=$9 interval=${10}
    local dir="$root/run/opt/$name"
    mkdir -p "$dir"
    names+=("$name")
    (
        nvcc "${flags[@]}" -DHYBRID_REGION_SCHEDULER_LAYOUT="$topology" -DHYBRID_REGION_COUNT_MAILBOXES="$counts" \
             -DHYBRID_REGION_TENSOR_PREFETCH="$prefetch" -DHYBRID_REGION_TICK_UNROLL="$unroll" \
             -DHYBRID_REGION_MMA_BEFORE_RECEIVE="$early" -DHYBRID_REGION_CUDA_WEIGHT_VECTOR="$vector" \
             -DHYBRID_REGION_RELAY_IDLE_NS="$idle" -DHYBRID_REGION_RELAY_IDLE_PERIOD="$interval" \
             -c "$src/region_relay.cu" -o "$dir/relay.o" > "$out/$name.ptxas.log" 2>&1
    ) &
    jobs+=($!)
}
stage compile_candidates
queue twot_sched_a twot_sched 1 0 0 5 3 1 64 1
queue twot_sched_b twot_sched 2 0 0 5 3 1 64 1
queue twot_sched_c twot_sched 3 0 0 5 3 1 64 1
queue twot_count twot_sched 0 1 0 5 3 1 64 1
queue twot_count_sched_a twot_sched 1 1 0 5 3 1 64 1
queue twot_count_sched_b twot_sched 2 1 0 5 3 1 64 1
queue twot_count_cadence2 twot_sched 0 1 0 5 3 1 64 2
queue twot_sched_a_cadence2 twot_sched 1 0 0 5 3 1 64 2
for mode in 1 2 3; do queue "twot_prefetch$mode" twot_compute 0 0 "$mode" 5 3 1 64 1; done
queue twot_prefetch1_u4m3 twot_compute 0 0 1 4 3 1 64 1
queue twot_prefetch2_u4m2 twot_compute 0 0 2 4 2 1 64 1
for job in "${jobs[@]}"; do wait "$job" || true; done
for topology in 1 2 3; do wait "${host_jobs[$topology]}" || true; done
for name in "${names[@]}"; do
    object="$direct"
    case "$name" in
        twot_sched_a|twot_count_sched_a|twot_sched_a_cadence2) object="run/twot/direct1.o" ;;
        twot_sched_b|twot_count_sched_b) object="run/twot/direct2.o" ;;
        twot_sched_c) object="run/twot/direct3.o" ;;
    esac
    dir="$root/run/opt/$name"
    if test -s "$dir/relay.o" && test -s "$object"; then
        nvcc -arch=sm_86 -shared "$object" "$dir/relay.o" -o "$dir/libregion_snn.so"
    fi
done
stage wait_for_previous
while ! test -s sustain_final.status; do sleep 3; done
stage verify_candidates
variants=(baseline "$base")
printf 'variant,status\n' > "$out/acceptance.csv"
for name in "${names[@]}"; do
    lib="$root/run/opt/$name/libregion_snn.so"
    result=compile_failed
    if test -s "$lib"; then
        result=marker_or_frozen_check_failed
        if SNN_BENCH_TICKS=1024 run/twot_sweep 1 1 1 baseline "$base" "$name" "$lib" > /dev/null 2> "$out/$name.check.log"; then
            variants+=("$name" "$lib")
            result=accepted
            sha256sum "$lib" >> "$out/build.SHA256"
        fi
    fi
    printf '%s,%s\n' "$name" "$result" >> "$out/acceptance.csv"
done
nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu --format=csv -lms 250 > "$out/telemetry.csv" &
telemetry=$!
trap 'kill "$telemetry" 2>/dev/null || true' EXIT
stage long_screen
SNN_BENCH_TICKS=300000 run/twot_sweep 7 1 0 "${variants[@]}" > "$out/screen300k.csv" 2> "$out/screen300k.log"
mapfile -t best < <(tail -n +2 "$out/screen300k.csv" | sort -t, -k9,9nr | cut -d, -f1 | grep -v '^baseline$' | head -3)
variants=(baseline "$base")
for name in "${best[@]}"; do variants+=("$name" "$root/run/opt/$name/libregion_snn.so"); done
stage holdout
for seed in 2 37; do SNN_BENCH_TICKS=300000 run/twot_sweep 17 "$seed" 0 "${variants[@]}" > "$out/seed$seed.csv" 2> "$out/seed$seed.log"; done
stage done

