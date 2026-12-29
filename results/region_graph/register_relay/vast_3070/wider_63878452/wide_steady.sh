#!/usr/bin/env bash
set -euo pipefail
cd /root/snn
root=$PWD
out="$root/run/out/wide_steady"
mkdir -p "$out"
export PATH="/usr/local/cuda/bin:${HOME}/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="$root/run/ring:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
base="$root/run/opt/g12_w12mid_t4e12u5/libregion_snn.so"
common=(-O3 -std=c++17 -lineinfo -arch=sm_86 -Xcompiler=-fPIC -Xptxas=-v -DHYBRID_REGION_RESIDENT_CTAS=46 -DHYBRID_REGION_COMPUTE_WARPS=12 -DHYBRID_REGION_MAILBOX_STRIDE_WORDS=1 --maxrregcount=128 -I"$root" -DHYBRID_REGION_RELAY_FORWARD_OUTPUT=1)
names=()
jobs=()
verify_and_time() {
    local shape name lib
    local -a variants=(desktop11 "$root/run/desktop/libregion_snn.so" g12_w12mid_t4e12u5 "$base" g10_w12light_t4e10u6 "$root/run/opt/g10_w12light_t4e10u6/libregion_snn.so" g1408_tensor_t0_e0_u4 "$root/run/opt/g1408_tensor_t0_e0_u4/libregion_snn.so" g1410_tensor_t0_e0_u4 "$root/run/opt/g1410_tensor_t0_e0_u4/libregion_snn.so")
    declare -A reference=([10]="$root/run/opt/g10_w12light_t4e10u6/libregion_snn.so" [12]="$base")
    for name in "${names[@]}"; do
        shape=${name%%_*}
        shape=${shape#g}
        lib="$root/run/opt/$name/libregion_snn.so"
        test -s "$lib" || continue
        local ref="${reference[$shape]:-$lib}"
        if run/wide_mid_sweep 1 1 1 "shape$shape" "$ref" "$name" "$lib" > /dev/null 2> "$out/$name.check.log"; then
            variants+=("$name" "$lib")
            reference[$shape]="$ref"
        fi
    done
    run/wide_long_sweep 7 1 0 "${variants[@]}" > "$out/screen_long.csv" 2> "$out/screen_long.log"
    variants=(desktop11 "$root/run/desktop/libregion_snn.so" g12_w12mid_t4e12u5 "$base" g10_w12light_t4e10u6 "$root/run/opt/g10_w12light_t4e10u6/libregion_snn.so")
    for shape in 6 8 10 12; do
        mapfile -t leading < <(tail -n +2 "$out/screen_long.csv" | sort -t, -k9,9nr | cut -d, -f1 | grep "^g${shape}_w12steady_" | sed -n '1p')
        for name in "${leading[@]}"; do variants+=("$name" "$root/run/opt/$name/libregion_snn.so"); done
    done
    mapfile -t leading < <(tail -n +2 "$out/screen_long.csv" | sort -t, -k9,9nr | cut -d, -f1 | grep '_tensor_' | sed -n '1p')
    for name in "${leading[@]}"; do variants+=("$name" "$root/run/opt/$name/libregion_snn.so"); done
    for seed in 2 37; do
        run/wide_long_sweep 21 "$seed" 0 "${variants[@]}" > "$out/seed$seed.csv" 2> "$out/seed$seed.log"
    done
}
compile() {
    local g=$1 t=$2 e=$3 u=$4 m=$5 b=$6 p=$7 name=$8
    local dir="$root/run/opt/$name"
    mkdir -p "$dir"
    nvcc "${common[@]}" -DHYBRID_REGION_CAPACITY_GROUPS="$g" -DHYBRID_REGION_SHARED_TENSOR_WORDS="$t" -DHYBRID_REGION_SHARED_EDGE_WORDS="$e" -DHYBRID_REGION_SHARED_TENSOR_BIAS="$b" -DHYBRID_REGION_TICK_UNROLL="$u" -DHYBRID_REGION_MMA_BEFORE_RECEIVE="$m" -DHYBRID_REGION_FUSE_CUDA_PAIRS="$p" -c wide_mid/region_relay.cu -o "$dir/relay.o" > "$out/$name.ptxas.log" 2>&1 &&
        nvcc -arch=sm_86 -shared "run/wide/midg$g/direct.o" "$dir/relay.o" -o "$dir/libregion_snn.so"
}
queue() {
    local name="g${1}_w12steady_t${2}e${3}u${4}m${5}b${6}p${7}"
    names+=("$name")
    compile "$@" "$name" &
    jobs+=($!)
}
sha256sum --quiet -c wide_mid/SOURCE.SHA256
cp wide_mid/SOURCE.SHA256 "$out/"
g++ -O3 -std=c++17 -DHYBRID_REGION_RESIDENT_CTAS=46 -DHYBRID_REGION_COMPUTE_WARPS=12 -DHYBRID_REGION_CAPACITY_GROUPS=6 -I"$root" wide_mid/full_lift.cpp -o run/wide/g6steady_metrics &
g++ -O3 -std=c++17 -DHYBRID_REGION_RESIDENT_CTAS=46 -DHYBRID_REGION_COMPUTE_WARPS=12 -DHYBRID_REGION_CAPACITY_GROUPS=8 -I"$root" wide_mid/full_lift.cpp -o run/wide/g8steady_metrics &
wait
for g in 6 8; do
    run/wide/g${g}steady_metrics > "$out/g$g.metrics.csv" || true
    if awk -F, 'NR==2 { pass=($11>=.255 && $11<.265 && $12>=.465 && $12<.475 && $13>=3.065 && $13<3.075) } END {exit !pass}' "$out/g$g.metrics.csv"; then
        mkdir -p "run/wide/midg$g"
        nvcc "${common[@]}" -DHYBRID_REGION_CAPACITY_GROUPS="$g" -c wide_mid/region_snn.cu -o "run/wide/midg$g/direct.o" > "$out/g$g.direct.ptxas.log" 2>&1
        queue "$g" 4 "$g" 5 3 0 1
        queue "$g" 4 "$g" 6 2 0 1
        queue "$g" 4 "$g" 4 2 0 0
    fi
done
cp run/out/wide_light/g10.metrics.csv run/out/wide_mid/g12.metrics.csv "$out/"
for u in 3 4 5; do queue 10 4 10 "$u" 3 0 1; done
queue 10 4 10 7 2 0 1
queue 10 4 10 8 2 0 1
queue 10 4 8 5 2 0 1
queue 12 4 10 5 3 0 1
queue 12 4 12 5 4 0 1
for job in "${jobs[@]}"; do wait "$job" || true; done
nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu --format=csv -lms 250 > "$out/telemetry.csv" &
telemetry=$!
trap 'kill "$telemetry" 2>/dev/null || true' EXIT
verify_and_time
find run/opt -path '*/*_w12steady_*/libregion_snn.so' -print0 | sort -z | xargs -0 -r sha256sum > "$out/build.SHA256"

