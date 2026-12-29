#!/usr/bin/env bash
set -euo pipefail
cd /root/snn
root=$PWD
out="$root/run/out/inside_combo"
mkdir -p "$out"
exec > >(tee "$out/progress.log") 2>&1
export PATH="/usr/local/cuda/bin:${HOME}/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="$root/run/ring:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
stage verify_sources
sha256sum --quiet -c inside_combo.SHA256
cp inside_combo.SHA256 inside_combo.sh "$out/"
base="$root/run/opt/sustain_fix1_4wait64/libregion_snn.so"
direct="$root/run/wide/midg12/direct.o"
sha256sum "$base" "$direct" > "$out/controls.SHA256"
g++ -O3 -std=c++17 inside_bias_select/sweep_long.cpp -ldl -o run/inside_combo_sweep
flags=(-O3 -std=c++17 -lineinfo -arch=sm_86 -Xcompiler=-fPIC -Xptxas=-v --maxrregcount=128
       -DHYBRID_REGION_RESIDENT_CTAS=46 -DHYBRID_REGION_COMPUTE_WARPS=12 -DHYBRID_REGION_CAPACITY_GROUPS=12
       -DHYBRID_REGION_MAILBOX_STRIDE_WORDS=1 -DHYBRID_REGION_SHARED_TENSOR_WORDS=4
       -DHYBRID_REGION_SHARED_EDGE_WORDS=12 -DHYBRID_REGION_SHARED_TENSOR_BIAS=0
       -DHYBRID_REGION_RELAY_FORWARD_OUTPUT=1 -DHYBRID_REGION_RELAY_FINISH_PERIOD=4
       -DHYBRID_REGION_FUSE_CUDA_PAIRS=1 -I"$root")
mkdir -p run/twot
names=()
jobs=()
queue() {
    local name=$1 src=$2 topology=$3 counts=$4 prefetch=$5 unroll=$6 early=$7 vector=$8 idle=$9 interval=${10} returns=${11} rotation=${12} epilogue=${13} pack=${14}
    local dir="$root/run/opt/$name"
    mkdir -p "$dir"
    names+=("$name")
    (
        nvcc "${flags[@]}" -DHYBRID_REGION_SCHEDULER_LAYOUT="$topology" -DHYBRID_REGION_LDMATRIX_WEIGHTS="$counts" \
             -DHYBRID_REGION_PACK_CURRENT="$prefetch" -DHYBRID_REGION_TICK_UNROLL="$unroll" \
             -DHYBRID_REGION_MMA_BEFORE_RECEIVE="$early" -DHYBRID_REGION_CUDA_WEIGHT_VECTOR="$vector" \
             -DHYBRID_REGION_RELAY_IDLE_NS="$idle" -DHYBRID_REGION_RELAY_IDLE_PERIOD="$interval" \
             -DHYBRID_REGION_SHARED_TENSOR_WORDS=4 -DHYBRID_REGION_LATTICE_RETURN_PAIRS="$returns" -DHYBRID_REGION_TILE_ROTATION="$rotation" -DHYBRID_REGION_CUDA_EPILOGUE="$epilogue" -DHYBRID_REGION_PACK_WEIGHT_TILES="$pack" -c "$src/region_relay.cu" -o "$dir/relay.o" > "$out/$name.ptxas.log" 2>&1
    ) &
    jobs+=($!)
}
stage compile_candidates
queue inside_cross_sched_p4n2 inside_fold_weights 1 0 2 5 3 1 64 1 4 0 0 2
queue inside_cross_sched_p4n4 inside_fold_weights 1 0 2 5 3 1 64 1 4 0 0 4
queue inside_cross_sched_p4r222 inside_fold_schedule 1 0 2 5 2 1 64 1 4 2 2 0
queue inside_cross_sched_p4r023 inside_fold_schedule 1 0 2 5 3 1 64 1 4 0 2 0
queue inside_cross_sched_p4r303 inside_fold_schedule 1 0 2 5 3 1 64 1 4 3 0 0
for topology in 4 5 6 7; do
    name="inside_balance_$topology"
    names+=("$name")
    (
        dir="$root/run/opt/$name"
        mkdir -p "$dir"
        nvcc "${flags[@]}" -DHYBRID_REGION_SCHEDULER_LAYOUT="$topology" \
            -c inside_balance/region_snn.cu -o "$dir/direct.o" > "$out/$name.ptxas.log" 2>&1
        nvcc -arch=sm_86 -shared "$dir/direct.o" "$root/run/opt/inside_bias_sched_p4/relay.o" -o "$dir/libregion_snn.so"
    ) &
    jobs+=($!)
done
for job in "${jobs[@]}"; do wait "$job" || true; done
for name in "${names[@]}"; do
    object="$direct"
    if [[ "$name" == *sched* ]]; then object="run/twot/direct1.o"; fi
    dir="$root/run/opt/$name"
    if test -s "$dir/relay.o" && test -s "$object"; then
        nvcc -arch=sm_86 -shared "$object" "$dir/relay.o" -o "$dir/libregion_snn.so"
    fi
done
stage wait_for_previous
while ! test -s inside_tune.status; do sleep 3; done
stage verify_candidates
variants=(baseline "$base" inside_bias_sched_p4 "$root/run/opt/inside_bias_sched_p4/libregion_snn.so")
printf 'variant,status\n' > "$out/acceptance.csv"
for name in "${names[@]}"; do
    lib="$root/run/opt/$name/libregion_snn.so"
    result=compile_failed
    if test -s "$lib"; then
        result=marker_or_frozen_check_failed
        if SNN_BENCH_TICKS=1024 run/inside_combo_sweep 1 1 1 baseline "$base" "$name" "$lib" > /dev/null 2> "$out/$name.check.log"; then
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
SNN_BENCH_TICKS=300000 run/inside_combo_sweep 7 1 0 "${variants[@]}" > "$out/screen300k.csv" 2> "$out/screen300k.log"
mapfile -t best < <(awk -F, 'NR>1 && $1!="baseline" && $1!="inside_bias_sched_p4" && $1!="inside_bias_sched_c0t0"' "$out/screen300k.csv" | sort -t, -k9,9nr | cut -d, -f1 | head -3)
variants=(baseline "$base" inside_bias_sched_p4 "$root/run/opt/inside_bias_sched_p4/libregion_snn.so")
for name in "${best[@]}"; do variants+=("$name" "$root/run/opt/$name/libregion_snn.so"); done
stage holdout
for seed in 2 37; do SNN_BENCH_TICKS=300000 run/inside_combo_sweep 9 "$seed" 0 "${variants[@]}" > "$out/seed$seed.csv" 2> "$out/seed$seed.log"; done
stage done
