#!/usr/bin/env bash
set -euo pipefail
cd /root/snn
root=$PWD
out="$root/run/out/sustain_vector"
mkdir -p "$out"
exec > >(tee "$out/progress.log") 2>&1
export PATH="/usr/local/cuda/bin:${HOME}/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="$root/run/ring:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
stage verify_sources
sha256sum --quiet -c sustain_vector/SOURCE.SHA256
base="$root/run/wide_winner/g12_w12mid_t4e12u5/libregion_snn.so"
direct="$root/run/wide/midg12/direct.o"
sha256sum "$base" "$direct" > "$out/controls.SHA256"
cp sustain_vector/SOURCE.SHA256 "$out/"
cp run/out/wide_mid/g12.metrics.csv "$out/graph.csv"
g++ -O3 -std=c++17 sustain_vector/sweep_long.cpp -ldl -o run/sustain_vector_sweep
flags=(-O3 -std=c++17 -lineinfo -arch=sm_86 -Xcompiler=-fPIC -Xptxas=-v --maxrregcount=128
       -DHYBRID_REGION_RESIDENT_CTAS=46 -DHYBRID_REGION_COMPUTE_WARPS=12 -DHYBRID_REGION_CAPACITY_GROUPS=12
       -DHYBRID_REGION_MAILBOX_STRIDE_WORDS=1 -DHYBRID_REGION_SHARED_TENSOR_WORDS=4
       -DHYBRID_REGION_SHARED_EDGE_WORDS=12 -DHYBRID_REGION_SHARED_TENSOR_BIAS=0
       -DHYBRID_REGION_RELAY_FORWARD_OUTPUT=1 -DHYBRID_REGION_FUSE_CUDA_PAIRS=1 -I"$root")
names=()
jobs=()
queue() {
    local name=$1 vector=$2 finish=$3 idle=$4 unroll=$5 early=$6
    local dir="$root/run/opt/$name"
    mkdir -p "$dir"
    names+=("$name")
    (
        nvcc "${flags[@]}" -DHYBRID_REGION_CUDA_WEIGHT_VECTOR="$vector" -DHYBRID_REGION_RELAY_FINISH_PERIOD="$finish" \
             -DHYBRID_REGION_RELAY_IDLE_NS="$idle" -DHYBRID_REGION_TICK_UNROLL="$unroll" -DHYBRID_REGION_MMA_BEFORE_RECEIVE="$early" \
             -c sustain_vector/region_relay.cu -o "$dir/relay.o" > "$out/$name.ptxas.log" 2>&1
        nvcc -arch=sm_86 -shared "$direct" "$dir/relay.o" -o "$dir/libregion_snn.so"
    ) &
    jobs+=($!)
}
stage compile
queue sustain_vec2_u4m2    2 1 0 4 2
queue sustain_vec2_u5m2    2 1 0 5 2
queue sustain_vec2_u5m3    2 1 0 5 3
queue sustain_vec2_u6m2    2 1 0 6 2
queue sustain_vec2_u6m3    2 1 0 6 3
queue sustain_vec1_u5m3    1 1 0 5 3
queue sustain_vec2_finish4 2 4 0 5 3
queue sustain_vec2_idle32  2 1 32 5 3
for job in "${jobs[@]}"; do wait "$job" || true; done
stage wait_for_main
while ! test -s sustain_main.status; do sleep 3; done
stage marker_and_local_equivalence
variants=(original "$base")
printf 'variant,status\n' > "$out/acceptance.csv"
for name in "${names[@]}"; do
    lib="$root/run/opt/$name/libregion_snn.so"
    result=compile_failed
    if test -s "$lib"; then
        result=marker_or_frozen_check_failed
        if SNN_BENCH_TICKS=1024 run/sustain_vector_sweep 1 1 1 original "$base" "$name" "$lib" > /dev/null 2> "$out/$name.check.log"; then
            variants+=("$name" "$lib")
            result=accepted
            sha256sum "$lib" >> "$out/build.SHA256"
        fi
    fi
    printf '%s,%s\n' "$name" "$result" >> "$out/acceptance.csv"
done
if test -s run/out/sustain_main/seed37.csv; then
    mapfile -t prior < <(tail -n +2 run/out/sustain_main/seed37.csv | sort -t, -k9,9nr | cut -d, -f1 | grep -v '^original$' | head -2)
    for name in "${prior[@]}"; do
        lib="$root/run/opt/$name/libregion_snn.so"
        if test -s "$lib"; then variants+=("$name" "$lib"); fi
    done
fi
nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu --format=csv -lms 250 > "$out/telemetry.csv" &
telemetry=$!
trap 'kill "$telemetry" 2>/dev/null || true' EXIT
stage long_screen
SNN_BENCH_TICKS=300000 run/sustain_vector_sweep 9 1 0 "${variants[@]}" > "$out/screen300k.csv" 2> "$out/screen300k.log"
mapfile -t best < <(tail -n +2 "$out/screen300k.csv" | sort -t, -k9,9nr | cut -d, -f1 | grep -v '^original$' | head -4)
variants=(original "$base")
for name in "${best[@]}"; do variants+=("$name" "$root/run/opt/$name/libregion_snn.so"); done
stage long_holdout
for seed in 2 37; do SNN_BENCH_TICKS=300000 run/sustain_vector_sweep 21 "$seed" 0 "${variants[@]}" > "$out/seed$seed.csv" 2> "$out/seed$seed.log"; done
stage done

