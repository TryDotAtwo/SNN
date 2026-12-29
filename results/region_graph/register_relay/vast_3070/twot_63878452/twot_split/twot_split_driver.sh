#!/usr/bin/env bash
set -euo pipefail
cd /root/snn
root=$PWD
out="$root/run/out/twot_split"
mkdir -p "$out"
exec > >(tee "$out/progress.log") 2>&1
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH="$root/run/ring:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
cp twot_split/run.sh twot_split_driver.sh "$out/"
for idle in 0 64 128; do
    (
    flags=(-O3 -std=c++17 -lineinfo -arch=sm_86 -Xcompiler=-fPIC -Xptxas=-v
           -DHYBRID_REGION_RESIDENT_CTAS=46 -DHYBRID_REGION_COMPUTE_WARPS=12
           -DHYBRID_REGION_CAPACITY_GROUPS=12 -DHYBRID_REGION_MAILBOX_STRIDE_WORDS=1 -I"$root")
    dir="$root/run/opt/twot_split_$idle"
    mkdir -p "$dir"
    nvcc "${flags[@]}" --maxrregcount=128 -DHYBRID_REGION_SHARED_TENSOR_WORDS=4 \
         -DHYBRID_REGION_SHARED_EDGE_WORDS=12 -DHYBRID_REGION_SHARED_TENSOR_BIAS=0 \
         -DHYBRID_REGION_RELAY_FORWARD_OUTPUT=1 -DHYBRID_REGION_FUSE_CUDA_PAIRS=1 \
         -DHYBRID_REGION_TICK_UNROLL=5 -DHYBRID_REGION_MMA_BEFORE_RECEIVE=3 \
         -DHYBRID_REGION_RELAY_IDLE_NS="$idle" -c twot_split/region_relay.cu -o "$dir/relay.o" > "$out/relay$idle.log" 2>&1
    ) &
done
host="$root/run/twot/split_direct.o"
nvcc -O3 -std=c++17 -lineinfo -arch=sm_86 -Xcompiler=-fPIC -Xptxas=-v \
    -DHYBRID_REGION_RESIDENT_CTAS=46 -DHYBRID_REGION_COMPUTE_WARPS=12 \
    -DHYBRID_REGION_CAPACITY_GROUPS=12 -DHYBRID_REGION_MAILBOX_STRIDE_WORDS=1 -I"$root" \
    -c twot_split/region_snn.cu -o "$host" > "$out/direct.log" 2>&1
wait || true
baseline="$root/run/opt/sustain_fix1_4wait64/libregion_snn.so"
variants=(baseline "$baseline" twot_sched_a "$root/run/opt/twot_sched_a/libregion_snn.so")
for idle in 0 64 128; do
    dir="$root/run/opt/twot_split_$idle"
    if test -s "$dir/relay.o"; then
        nvcc -arch=sm_86 -shared "$host" "$dir/relay.o" -o "$dir/libregion_snn.so"
        sha256sum "$dir/libregion_snn.so" >> "$out/build.SHA256"
    fi
done
while ! test -s twot_bank.status; do sleep 3; done
echo checking
for idle in 0 64 128; do
    dir="$root/run/opt/twot_split_$idle"
    if test -s "$dir/libregion_snn.so" && SNN_BENCH_TICKS=1024 run/twot_sweep 1 1 1 baseline "$baseline" "twot_split_$idle" "$dir/libregion_snn.so" > /dev/null 2> "$out/split$idle.check.log"; then
        variants+=("twot_split_$idle" "$dir/libregion_snn.so")
    fi
done
echo timing
for seed in 1 2 37; do
    SNN_BENCH_TICKS=300000 run/twot_sweep 17 "$seed" 0 "${variants[@]}" > "$out/seed$seed.csv" 2> "$out/seed$seed.log"
done
echo done

