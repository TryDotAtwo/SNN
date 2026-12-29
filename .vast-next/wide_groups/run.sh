#!/usr/bin/env bash
set -euo pipefail
cd /root/snn
root=$PWD
out="$root/run/out/wide_groups"
mkdir -p "$out"
exec > >(tee "$out/progress.log") 2>&1
export PATH="/usr/local/cuda/bin:${HOME}/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="$root/run/ring:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
stage verify_sources
sha256sum --quiet -c wide_groups/SOURCE.SHA256
flags=(-O3 -std=c++17 -lineinfo -arch=sm_86 -Xcompiler=-fPIC -Xptxas=-v -DHYBRID_REGION_RESIDENT_CTAS=46 -DHYBRID_REGION_COMPUTE_WARPS=11 -DHYBRID_REGION_MAILBOX_STRIDE_WORDS=1 --maxrregcount=168 -I"$root")
g++ -O3 -std=c++17 wide_groups/sweep.cpp -ldl -o run/wide_group_sweep
declare -A ready=()
declare -A pending=()
prepare() {
    local g=$1
    local dir="$root/run/wide/g$g"
    mkdir -p "$dir"
    nvcc "${flags[@]}" -DHYBRID_REGION_CAPACITY_GROUPS="$g" -c wide_groups/region_snn.cu -o "$dir/direct.o" > "$out/g$g.direct.ptxas.log" 2>&1
    g++ -O3 -std=c++17 -DHYBRID_REGION_RESIDENT_CTAS=46 -DHYBRID_REGION_COMPUTE_WARPS=11 -DHYBRID_REGION_CAPACITY_GROUPS="$g" -I"$root" wide_groups/full_lift.cpp -o "$dir/metrics"
    "$dir/metrics" > "$out/g$g.metrics.csv"
    awk -F, 'NR==2 {pass=($11>=.255 && $11<.265 && $12>=.465 && $12<.475 && $13>=3.065 && $13<3.075)} END {exit !pass}' "$out/g$g.metrics.csv"
}
for g in 16 18 20 22 24; do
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
              nvcc -arch=sm_86 -shared "run/wide/g$g/direct.o" "run/opt/$name/relay.o" -o "run/opt/$name/libregion_snn.so"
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
    nvcc "${flags[@]}" -DHYBRID_REGION_CAPACITY_GROUPS="$g" -DHYBRID_REGION_SHARED_TENSOR_WORDS="$tensor" -DHYBRID_REGION_SHARED_EDGE_WORDS="$edge" -DHYBRID_REGION_SHARED_TENSOR_BIAS=1 -DHYBRID_REGION_TICK_UNROLL="$unroll" -DHYBRID_REGION_MMA_BEFORE_RECEIVE="$early" -DHYBRID_REGION_RELAY_FORWARD_OUTPUT=1 -DHYBRID_REGION_VECTOR_EDGE_LOAD="$vector" -DHYBRID_REGION_PHASE_BY_REGION="$phase" -c wide_groups/region_relay.cu -o "$dir/relay.o" > "$out/$name.ptxas.log" 2>&1
}
queue() {
    names+=("$1")
    batch+=("$1")
    compile "$@" &
    jobs+=($!)
    if (( ${#jobs[@]} == 6 )); then link_batch; fi
}
stage compile_groups
for g in 16 18 20 22 24; do
    e=$((g - 14))
    queue "g${g}_widegroup_base" "$g" 0 0 4 2 0 0
    queue "g${g}_widegroup_local" "$g" 0 "$e" 4 2 1 1
    queue "g${g}_widegroup_more" "$g" 0 "$((e+6))" 4 2 1 1
    queue "g${g}_widegroup_local2" "$g" 0 "$((e+2))" 2 2 1 1
    queue "g${g}_widegroup_tile2" "$g" 2 "$e" 4 2 1 1
done
link_batch
stage await_schedule
while ! test -s wide_schedule.status; do sleep 5; done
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
        if run/wide_group_sweep 1 1 1 "reference$g" "$ref" "$name" "$lib" > /dev/null 2> "$out/$name.check.log"; then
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
    run/wide_group_sweep 17 1 0 "${variants[@]}" > "$out/screen.csv" 2> "$out/screen.log"
    variants=(w11_recheck "$baseline")
    for g in 16 18 20 22 24; do
        mapfile -t best < <(tail -n +2 "$out/screen.csv" | sort -t, -k9,9nr | cut -d, -f1 | grep "^g${g}_widegroup_" | sed -n '1,2p')
        for name in "${best[@]}"; do variants+=("$name" "$root/run/opt/$name/libregion_snn.so"); done
    done
    if test -s run/out/wide_schedule/seed1.csv; then
        best_w12=$(awk -F, '$1 ~ /^w12/ { total[$1]+=$9 } END {for(name in total) print name,total[name]}' run/out/wide_schedule/seed{1,2,17}.csv | sort -k2,2nr | sed -n '1p' | cut -d' ' -f1)
        if [[ -n "$best_w12" ]]; then variants+=("$best_w12" "$root/run/opt/$best_w12/libregion_snn.so"); fi
    fi
    for seed in 1 2 17; do
        run/wide_group_sweep 31 "$seed" 0 "${variants[@]}" > "$out/seed$seed.csv" 2> "$out/seed$seed.log"
    done
fi
cp wide_groups/SOURCE.SHA256 "$out/"
find run/opt -path '*/*_widegroup_*/libregion_snn.so' -print0 | sort -z | xargs -0 -r sha256sum > "$out/build.SHA256"
stage done
