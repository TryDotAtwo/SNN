#!/usr/bin/env bash
set -euo pipefail
cd /root/snn
root=$PWD
out="$root/run/out/wide_group_refine"
mkdir -p "$out"
exec > >(tee "$out/progress.log") 2>&1
export PATH="/usr/local/cuda/bin:${HOME}/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="$root/run/ring:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
stage verify_sources
sha256sum --quiet -c wide_group_refine/SOURCE.SHA256
flags=(-O3 -std=c++17 -lineinfo -arch=sm_86 -Xcompiler=-fPIC -Xptxas=-v -DHYBRID_REGION_RESIDENT_CTAS=46 -DHYBRID_REGION_COMPUTE_WARPS=11 -DHYBRID_REGION_MAILBOX_STRIDE_WORDS=1 --maxrregcount=168 -I"$root")
g++ -O3 -std=c++17 wide_group_refine/sweep.cpp -ldl -o run/wide_refine_sweep
declare -A ready=()
declare -A pending=()
prepare() {
    local g=$1
    local dir="$root/run/wide/refineg$g"
    mkdir -p "$dir"
    nvcc "${flags[@]}" -DHYBRID_REGION_CAPACITY_GROUPS="$g" -c wide_group_refine/region_snn.cu -o "$dir/direct.o" > "$out/g$g.direct.ptxas.log" 2>&1
    g++ -O3 -std=c++17 -DHYBRID_REGION_RESIDENT_CTAS=46 -DHYBRID_REGION_COMPUTE_WARPS=11 -DHYBRID_REGION_CAPACITY_GROUPS="$g" -I"$root" wide_group_refine/full_lift.cpp -o "$dir/metrics"
    "$dir/metrics" > "$out/g$g.metrics.csv"
    awk -F, 'NR==2 {pass=($11>=.255 && $11<.265 && $12>=.465 && $12<.475 && $13>=3.065 && $13<3.075)} END {exit !pass}' "$out/g$g.metrics.csv"
}
for g in 16 18 20; do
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
              nvcc -arch=sm_86 -shared "run/wide/refineg$g/direct.o" "run/opt/$name/relay.o" -o "run/opt/$name/libregion_snn.so"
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
    nvcc "${flags[@]}" -DHYBRID_REGION_CAPACITY_GROUPS="$g" -DHYBRID_REGION_SHARED_TENSOR_WORDS="$tensor" -DHYBRID_REGION_SHARED_EDGE_WORDS="$edge" -DHYBRID_REGION_SHARED_TENSOR_BIAS=1 -DHYBRID_REGION_TICK_UNROLL="$unroll" -DHYBRID_REGION_MMA_BEFORE_RECEIVE="$early" -DHYBRID_REGION_RELAY_FORWARD_OUTPUT=1 -DHYBRID_REGION_VECTOR_EDGE_LOAD="$vector" -DHYBRID_REGION_PHASE_BY_REGION="$phase" -c wide_group_refine/region_relay.cu -o "$dir/relay.o" > "$out/$name.ptxas.log" 2>&1
}
queue() {
    names+=("$1")
    batch+=("$1")
    compile "$@" &
    jobs+=($!)
    if (( ${#jobs[@]} == 6 )); then link_batch; fi
}
stage refine_groups
for early in 0 1 3 4; do
    queue "g16_refine_e2_u4_m$early" 16 0 2 4 "$early" 1 1
done
for u in 3 5 6 7 8; do
    queue "g16_refine_e2_u$u" 16 0 2 "$u" 2 1 1
done
for u in 4 6 8; do
    queue "g16_refine_e0_u${u}_m4" 16 0 0 "$u" 4 0 0
done
for edge in 4 6 12; do
    queue "g16_refine_e${edge}_u4" 16 0 "$edge" 4 2 1 1
    queue "g18_refine_e${edge}_u4" 18 0 "$edge" 4 4 1 1
done
for u in 3 5 6 8; do
    queue "g18_refine_e10_u$u" 18 0 10 "$u" 2 1 1
done
queue g18_refine_e12_u6_m4 18 0 12 6 4 1 1
queue g18_refine_t2_e8_u6 18 2 8 6 2 1 1
queue g20_refine_t2_e8_u4 20 2 8 4 2 1 1
link_batch
stage await_compact
while ! test -s wide_compact.status; do sleep 5; done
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
        if run/wide_refine_sweep 1 1 1 "reference$g" "$ref" "$name" "$lib" > /dev/null 2> "$out/$name.check.log"; then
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
    run/wide_refine_sweep 17 1 0 "${variants[@]}" > "$out/screen.csv" 2> "$out/screen.log"
    variants=(w11_recheck "$baseline")
    for g in 16 18 20; do
        mapfile -t best < <(tail -n +2 "$out/screen.csv" | sort -t, -k9,9nr | cut -d, -f1 | grep "^g${g}_refine_" | sed -n '1,2p')
        for name in "${best[@]}"; do variants+=("$name" "$root/run/opt/$name/libregion_snn.so"); done
    done
    for name in g16_widegroup_local g18_widegroup_more w12_stock_t4_u4; do
        lib="$root/run/opt/$name/libregion_snn.so"
        if test -f "$lib"; then variants+=("$name" "$lib"); fi
    done
    for seed in 1 2 17; do
        run/wide_refine_sweep 31 "$seed" 0 "${variants[@]}" > "$out/seed$seed.csv" 2> "$out/seed$seed.log"
    done
fi
cp wide_group_refine/SOURCE.SHA256 "$out/"
find run/opt -path '*/*_refine_*/libregion_snn.so' -print0 | sort -z | xargs -0 -r sha256sum > "$out/build.SHA256"
stage done
