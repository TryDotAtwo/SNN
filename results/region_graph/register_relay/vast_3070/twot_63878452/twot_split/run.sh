#!/usr/bin/env bash
set -euo pipefail
pkg=$(cd "$(dirname "$0")" && pwd)
root=${SNN_ROOT:-/root/snn}
out=${SNN_SPLIT_OUT:-"$root/run/opt/twot_split"}
mkdir -p "$out"
flags=(-O3 -std=c++17 -lineinfo -arch=sm_86 -Xcompiler=-fPIC -Xptxas=-v
       -DHYBRID_REGION_RESIDENT_CTAS=46 -DHYBRID_REGION_COMPUTE_WARPS=12
       -DHYBRID_REGION_CAPACITY_GROUPS=12 -DHYBRID_REGION_MAILBOX_STRIDE_WORDS=1
       -I"$root")
# Physical launch size belongs to this candidate's host dispatch as well.
nvcc "${flags[@]}" -c "$pkg/region_snn.cu" -o "$out/direct.o" > "$out/direct.log" 2>&1 &
host=$!
nvcc "${flags[@]}" --maxrregcount=128 -DHYBRID_REGION_SHARED_TENSOR_WORDS=4 \
     -DHYBRID_REGION_SHARED_EDGE_WORDS=12 -DHYBRID_REGION_SHARED_TENSOR_BIAS=0 \
     -DHYBRID_REGION_RELAY_FORWARD_OUTPUT=1 -DHYBRID_REGION_FUSE_CUDA_PAIRS=1 \
     -DHYBRID_REGION_TICK_UNROLL=5 -DHYBRID_REGION_MMA_BEFORE_RECEIVE=3 \
     -c "$pkg/region_relay.cu" -o "$out/relay.o" > "$out/relay.log" 2>&1 &
device=$!
wait "$host" || { cat "$out/direct.log"; exit 1; }
wait "$device" || { cat "$out/relay.log"; exit 1; }
nvcc -arch=sm_86 -shared "$out/direct.o" "$out/relay.o" -o "$out/libregion_snn.so"
g++ -O3 -std=c++17 "$pkg/sweep_long.cpp" -ldl -o "$out/sweep"
if [[ ${1:-} == --compile-only ]]; then exit 0; fi
base=${SNN_SPLIT_BASE:-"$root/run/wide_winner/g12_w12mid_t4e12u5/libregion_snn.so"}
SNN_BENCH_TICKS=1024 "$out/sweep" 1 1 1 original "$base" split "$out/libregion_snn.so" > "$out/check.csv" 2> "$out/check.log"
for seed in 2 37; do
    SNN_BENCH_TICKS=300000 "$out/sweep" "${SNN_SAMPLES:-17}" "$seed" 0 original "$base" split "$out/libregion_snn.so" > "$out/seed$seed.csv" 2> "$out/seed$seed.log"
done
