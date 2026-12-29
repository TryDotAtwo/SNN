#!/usr/bin/env bash
set -euo pipefail
cd /root/snn
root=$PWD
out="$root/run/out/wide_tidy"
mkdir -p "$out"
export PATH="/usr/local/cuda/bin:${HOME}/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="$root/run/ring:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
base="$root/run/opt/g12_w12mid_t4e12u5/libregion_snn.so"
common=(-O3 -std=c++17 -lineinfo -arch=sm_86 -Xcompiler=-fPIC -Xptxas=-v -DHYBRID_REGION_RESIDENT_CTAS=46 -DHYBRID_REGION_COMPUTE_WARPS=12 -DHYBRID_REGION_MAILBOX_STRIDE_WORDS=1 --maxrregcount=128 -I"$root" -DHYBRID_REGION_RELAY_FORWARD_OUTPUT=1)
names=()
jobs=()
verify_and_time() {
    local shape name lib
    local -a variants=(w11_recheck "$root/run/desktop/libregion_snn.so" g12_w12mid_t4e12u5 "$base" w12_sched_u4_m4 "$root/run/opt/w12_sched_u4_m4/libregion_snn.so")
    for name in "${names[@]}"; do
        shape=${name%%_*}
        shape=${shape#g}
        lib="$root/run/opt/$name/libregion_snn.so"
        test -s "$lib" || continue
        if run/wide_mid_sweep 1 1 1 "g${shape}_w12mid_t4e${shape}u4" "$root/run/opt/g${shape}_w12mid_t4e${shape}u4/libregion_snn.so" "$name" "$lib" > /dev/null 2> "$out/$name.check.log"; then
            variants+=("$name" "$lib")
        fi
    done
    run/wide_mid_sweep 15 1 0 "${variants[@]}" > "$out/screen.csv" 2> "$out/screen.log"
    variants=(w11_recheck "$root/run/desktop/libregion_snn.so" g12_w12mid_t4e12u5 "$base" w12_sched_u4_m4 "$root/run/opt/w12_sched_u4_m4/libregion_snn.so")
    for shape in 12 14; do
        mapfile -t leading < <(tail -n +2 "$out/screen.csv" | sort -t, -k9,9nr | cut -d, -f1 | grep "^g${shape}_w12tidy_" | sed -n '1,2p')
        for name in "${leading[@]}"; do variants+=("$name" "$root/run/opt/$name/libregion_snn.so"); done
    done
    for seed in 1 2 17; do
        run/wide_mid_sweep 31 "$seed" 0 "${variants[@]}" > "$out/seed$seed.csv" 2> "$out/seed$seed.log"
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
    local name="g${1}_w12tidy_t${2}e${3}u${4}m${5}b${6}p${7}"
    names+=("$name")
    compile "$@" "$name" &
    jobs+=($!)
}
sha256sum --quiet -c wide_mid/SOURCE.SHA256
cp wide_mid/SOURCE.SHA256 "$out/"
for u in 3 7 8; do queue 14 4 14 "$u" 2 0 1; done
queue 14 4 12 4 3 0 1
queue 14 4 14 4 4 0 1
queue 14 3 14 4 2 0 1
queue 14 2 14 4 2 1 1
queue 14 4 14 3 3 0 1
queue 14 4 14 4 2 0 0
queue 12 4 12 6 3 0 1
queue 12 4 12 4 3 0 1
for job in "${jobs[@]}"; do wait "$job" || true; done
while ! test -s wide_mid.status; do sleep 3; done
verify_and_time
find run/opt -path '*/*_w12tidy_*/libregion_snn.so' -print0 | sort -z | xargs -0 -r sha256sum > "$out/build.SHA256"

