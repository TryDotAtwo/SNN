#!/usr/bin/env bash
set -euo pipefail
cd /root/snn
root=$PWD
out="$root/run/out/wide_mid"
mkdir -p "$out"
exec > >(tee "$out/progress.log") 2>&1
export PATH="/usr/local/cuda/bin:${HOME}/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="$root/run/ring:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
stage verify_sources
sha256sum --quiet -c wide_mid/SOURCE.SHA256
flags=(-O3 -std=c++17 -lineinfo -arch=sm_86 -Xcompiler=-fPIC -Xptxas=-v -DHYBRID_REGION_RESIDENT_CTAS=46 -DHYBRID_REGION_COMPUTE_WARPS=12 -DHYBRID_REGION_MAILBOX_STRIDE_WORDS=1 -I"$root")
g++ -O3 -std=c++17 wide_mid/sweep.cpp -ldl -o run/wide_mid_sweep
declare -A ready=()
declare -A pending=()
prepare() {
    local g=$1
    local dir="$root/run/wide/midg$g"
    mkdir -p "$dir"
    nvcc "${flags[@]}" --maxrregcount=168 -DHYBRID_REGION_CAPACITY_GROUPS="$g" -c wide_mid/region_snn.cu -o "$dir/direct.o" > "$out/g$g.direct.ptxas.log" 2>&1
    g++ -O3 -std=c++17 -DHYBRID_REGION_RESIDENT_CTAS=46 -DHYBRID_REGION_COMPUTE_WARPS=12 -DHYBRID_REGION_CAPACITY_GROUPS="$g" -I"$root" wide_mid/full_lift.cpp -o "$dir/metrics"
    "$dir/metrics" > "$out/g$g.metrics.csv"
    awk -F, 'NR==2 {pass=($11>=.255 && $11<.265 && $12>=.465 && $12<.475 && $13>=3.065 && $13<3.075)} END {exit !pass}' "$out/g$g.metrics.csv"
}
for g in 11 12 13 14; do
    prepare "$g" &
    pending[$g]=$!
done
names=()
jobs=()
batch=()
link_batch() {
    for i in "${!jobs[@]}"; do
        if wait "${jobs[i]}"; then
            local name="${batch[i]}" g
            g="${name%%_*}"
            g="${g#g}"
            if [[ ! -v ready[$g] ]]; then
                if wait "${pending[$g]}"; then ready[$g]=1; else ready[$g]=0; fi
            fi
            if (( ready[$g] )); then
              nvcc -arch=sm_86 -shared "run/wide/midg$g/direct.o" "run/opt/$name/relay.o" -o "run/opt/$name/libregion_snn.so"
            fi
        fi
    done
    jobs=()
    batch=()
}
compile() {
    local name=$1 g=$2 tensor=$3 edge=$4 unroll=$5 early=$6 vector=$7 phase=$8
    local dir="$root/run/opt/$name"
    mkdir -p "$dir"
    local bias=1
    if (( tensor == 4 )); then bias=0; fi
    nvcc "${flags[@]}" --maxrregcount=128 -DHYBRID_REGION_CAPACITY_GROUPS="$g" -DHYBRID_REGION_SHARED_TENSOR_WORDS="$tensor" -DHYBRID_REGION_SHARED_EDGE_WORDS="$edge" -DHYBRID_REGION_SHARED_TENSOR_BIAS="$bias" -DHYBRID_REGION_TICK_UNROLL="$unroll" -DHYBRID_REGION_MMA_BEFORE_RECEIVE="$early" -DHYBRID_REGION_RELAY_FORWARD_OUTPUT=1 -DHYBRID_REGION_FUSE_CUDA_PAIRS="$phase" -c wide_mid/region_relay.cu -o "$dir/relay.o" > "$out/$name.ptxas.log" 2>&1
}
queue() {
    names+=("$1")
    batch+=("$1")
    compile "$@" &
    jobs+=($!)
    if (( ${#jobs[@]} == 6 )); then link_batch; fi
}
stage compile_w12_midpoint
for g in 11 12 13 14; do
    queue "g${g}_w12mid_t4e${g}u4" "$g" 4 "$g" 4 2 0 1
    queue "g${g}_w12mid_t4e${g}u6" "$g" 4 "$g" 6 2 0 1
    queue "g${g}_w12mid_t4e${g}u5" "$g" 4 "$g" 5 3 0 1
    high=$((g+2))
    queue "g${g}_w12mid_t4e${high}u4_m4" "$g" 4 "$high" 4 4 0 1
    queue "g${g}_w12mid_t4e${high}u6" "$g" 4 "$high" 6 2 0 1
done
queue g11_w12mid_t4e9u6 11 4 9 6 2 0 1
queue g12_w12mid_t4e10u4 12 4 10 4 2 0 1
queue g12_w12mid_t4e10u4_m4 12 4 10 4 4 0 1
link_batch
stage await_tensor
while ! test -s wide_tensor.status; do sleep 5; done
stage verify_groups
baseline="$root/run/desktop/libregion_snn.so"
variants=(w11_recheck "$baseline")
declare -A numeric=()
printf 'variant,registers,stack_bytes,spill_store_bytes,spill_load_bytes,status\n' > "$out/acceptance.csv"
for name in "${names[@]}"; do
    lib="$root/run/opt/$name/libregion_snn.so"
    g="${name%%_*}"
    g="${g#g}"
    comp="$out/$name.ptxas.log"
    regs=$(sed -nE 's/.*Used ([0-9]+) registers.*/\1/p' "$comp" | sed -n '1p')
    spill=$(sed -nE 's/.* ([0-9]+) bytes stack frame, ([0-9]+) bytes spill stores, ([0-9]+) bytes spill loads.*/\1,\2,\3/p' "$comp" | sed -n '1p')
    if ! test -f "$lib"; then
        status=compile_or_geometry_failed
    else
        ref="${numeric[$g]:-$lib}"
        if run/wide_mid_sweep 1 1 1 "reference$g" "$ref" "$name" "$lib" > /dev/null 2> "$out/$name.check.log"; then
            variants+=("$name" "$lib")
            numeric[$g]=$ref
            status=accepted
        else status=launch_route_or_digest_failed
        fi
    fi
    printf '%s,%s,%s,%s\n' "$name" "$regs" "${spill:-,,}" "$status" >> "$out/acceptance.csv"
done
stage time_groups
if (( ${#variants[@]} > 2 )); then
    run/wide_mid_sweep 17 1 0 "${variants[@]}" > "$out/screen.csv" 2> "$out/screen.log"
    variants=(w11_recheck "$baseline")
    for g in 11 12 13 14; do
        mapfile -t best < <(tail -n +2 "$out/screen.csv" | sort -t, -k9,9nr | cut -d, -f1 | grep "^g${g}_w12mid_" | sed -n '1,2p')
        for name in "${best[@]}"; do variants+=("$name" "$root/run/opt/$name/libregion_snn.so"); done
    done
    for name in g10_w12light_t4e10u6 g12_w12light_t4e12u4 g14_w12light_t4e14u4; do
        lib="$root/run/opt/$name/libregion_snn.so"
        if test -f "$lib"; then variants+=("$name" "$lib"); fi
    done
    for seed in 1 2 17; do
        run/wide_mid_sweep 31 "$seed" 0 "${variants[@]}" > "$out/seed$seed.csv" 2> "$out/seed$seed.log"
    done
fi
cp wide_mid/SOURCE.SHA256 "$out/"
find run/opt -path '*/*_w12mid_*/libregion_snn.so' -print0 | sort -z | xargs -0 -r sha256sum > "$out/build.SHA256"
stage done


