#!/usr/bin/env bash
set -euo pipefail
cd /root/snn
root=$PWD
out="$root/run/out/wide_opt"
mkdir -p "$out"
exec > >(tee "$out/progress.log") 2>&1
export PATH="/usr/local/cuda/bin:${HOME}/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="$root/run/ring:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
stage preflight_sources
sha256sum --quiet -c wide_opt/SOURCE.SHA256
flags=(-O3 -std=c++17 -lineinfo -arch=sm_86 -Xcompiler=-fPIC -Xptxas=-v -DHYBRID_REGION_RESIDENT_CTAS=46 -DHYBRID_REGION_MAILBOX_STRIDE_WORDS=1 -I"$root")
declare -A ready=()
declare -A pending=()
prepare() {
    local w=$1
    local dir="$root/run/wide/w$w"
    local direct_cap=128
    if (( w <= 12 )); then direct_cap=168; fi
    mkdir -p "$dir"
    nvcc "${flags[@]}" -DHYBRID_REGION_COMPUTE_WARPS="$w" --maxrregcount="$direct_cap" -c wide_opt/region_snn.cu -o "$dir/direct.o" > "$out/w$w.direct.ptxas.log" 2>&1
    g++ -O3 -std=c++17 -DHYBRID_REGION_RESIDENT_CTAS=46 -DHYBRID_REGION_COMPUTE_WARPS="$w" -I"$root" wide_opt/full_lift.cpp -o "$dir/metrics"
    "$dir/metrics" > "$out/w$w.metrics.csv"
    awk -F, 'NR==2 {pass=($11>=.255 && $11<.265 && $12>=.465 && $12<.475 && $13>=3.065 && $13<3.075)} END {exit !pass}' "$out/w$w.metrics.csv"
}
for w in 11 12 13 14 15; do
    prepare "$w" &
    pending[$w]=$!
done
names=()
jobs=()
batch=()
link_batch() {
    for i in "${!jobs[@]}"; do
        if wait "${jobs[i]}"; then
            local name="${batch[i]}" w
            w="${name%%_*}"
            w="${w#w}"
            if [[ ! -v ready[$w] ]]; then
                if wait "${pending[$w]}"; then ready[$w]=1; else ready[$w]=0; fi
            fi
            if (( ready[$w] )); then
              nvcc -arch=sm_86 -shared "run/wide/w$w/direct.o" "run/opt/$name/relay.o" -o "run/opt/$name/libregion_snn.so"
            fi
        fi
    done
    jobs=()
    batch=()
}
compile() {
    local name=$1 w=$2 cap=$3 tensor=$4 edge=$5 bias=$6 unroll=$7 early=$8 vector=$9
    shift 9
    local phase=$1 dir="$root/run/opt/$name"
    mkdir -p "$dir"
    nvcc "${flags[@]}" -DHYBRID_REGION_COMPUTE_WARPS="$w" --maxrregcount="$cap" -DHYBRID_REGION_SHARED_TENSOR_WORDS="$tensor" -DHYBRID_REGION_SHARED_EDGE_WORDS="$edge" -DHYBRID_REGION_SHARED_TENSOR_BIAS="$bias" -DHYBRID_REGION_TICK_UNROLL="$unroll" -DHYBRID_REGION_MMA_BEFORE_RECEIVE="$early" -DHYBRID_REGION_RELAY_FORWARD_OUTPUT=1 -DHYBRID_REGION_VECTOR_EDGE_LOAD="$vector" -DHYBRID_REGION_PHASE_BY_REGION="$phase" -c wide_opt/region_relay.cu -o "$dir/relay.o" > "$out/$name.ptxas.log" 2>&1
}
queue() {
    names+=("$1")
    batch+=("$1")
    compile "$@" &
    jobs+=($!)
    if (( ${#jobs[@]} == 6 )); then link_batch; fi
}
stage compile_opt
for u in 2 4 6; do
    queue "w11_wideopt_phase_u$u" 11 168 0 0 1 "$u" 2 0 1
done
for edge in 10 12 14; do
    queue "w12_wideopt_t2_e${edge}_m0" 12 128 2 "$edge" 1 1 0 1 1
    queue "w12_wideopt_t2_e${edge}_m2" 12 128 2 "$edge" 1 1 2 1 1
done
for u in 1 2; do
    queue "w12_wideopt_t4_e14_u$u" 12 128 4 14 0 "$u" 3 1 0
    queue "w12_wideopt_t0_e14_u$u" 12 128 0 14 1 "$u" 0 1 1
done
queue w12_wideopt_t2_u2_e12 12 128 2 12 1 2 0 1 1
queue w12_wideopt_t2_u4_e14 12 128 2 14 1 4 0 1 1
for w in 13 14 15; do
    edge=$(( 62 - (w - 12) * 4 - 48 ))
    vector=0
    if ((edge > 0)); then vector=1; fi
    for early in 0 2; do
        queue "w${w}_wideopt_t2_m$early" "$w" 128 2 "$edge" 1 1 "$early" "$vector" 1
        queue "w${w}_wideopt_t0_m$early" "$w" 128 0 14 1 1 "$early" 1 1
    done
    queue "w${w}_wideopt_t4_u1" "$w" 128 4 "$edge" 0 1 3 "$vector" 0
    queue "w${w}_wideopt_t2_u2" "$w" 128 2 "$edge" 1 2 0 "$vector" 1
done
link_batch
stage await_stock
while ! test -s wide_stock.status; do sleep 5; done
stage validate_opt
baseline="$root/run/desktop/libregion_snn.so"
variants=(w11_recheck "$baseline")
numeric11="$baseline"
declare -A numeric=([11]="$numeric11")
printf 'variant,registers,stack_bytes,spill_store_bytes,spill_load_bytes,status\n' > "$out/acceptance.csv"
for name in "${names[@]}"; do
    lib="$root/run/opt/$name/libregion_snn.so"
    w="${name%%_*}"
    w="${w#w}"
    comp="$out/$name.ptxas.log"
    regs=$(sed -nE 's/.*Used ([0-9]+) registers.*/\1/p' "$comp" | sed -n '1p')
    spill=$(sed -nE 's/.* ([0-9]+) bytes stack frame, ([0-9]+) bytes spill stores, ([0-9]+) bytes spill loads.*/\1,\2,\3/p' "$comp" | sed -n '1p')
    if ! test -f "$lib"; then
        status=compile_or_geometry_failed
    else
        ref="${numeric[$w]:-$lib}"
        if run/w46_sweep 1 1 1 "reference$w" "$ref" "$name" "$lib" > /dev/null 2> "$out/$name.check.log"; then
            variants+=("$name" "$lib")
            numeric[$w]=$ref
            status=accepted
        else status=launch_route_or_digest_failed
        fi
    fi
    printf '%s,%s,%s,%s\n' "$name" "$regs" "${spill:-,,}" "$status" >> "$out/acceptance.csv"
done
stage time_opt
if (( ${#variants[@]} > 2 )); then
    run/w46_sweep 17 1 0 "${variants[@]}" > "$out/screen.csv" 2> "$out/screen.log"
    declare -A selected=()
    variants=(w11_recheck "$baseline")
    for w in 11 12 13 14 15; do
        mapfile -t best < <(tail -n +2 "$out/screen.csv" | sort -t, -k9,9nr | cut -d, -f1 | grep "^w${w}_wideopt_" | sed -n '1,2p')
        for name in "${best[@]}"; do variants+=("$name" "$root/run/opt/$name/libregion_snn.so"); done
    done
    if test -s run/out/wide_stock/seed1.csv; then
        best_stock=$(awk -F, '$1 ~ /^w12_stock/ { total[$1]+=$9 } END {for(name in total) print name,total[name]}' run/out/wide_stock/seed{1,2,17}.csv | sort -k2,2nr | sed -n '1p' | cut -d' ' -f1)
        if [[ -n "$best_stock" ]]; then variants+=("$best_stock" "$root/run/opt/$best_stock/libregion_snn.so"); fi
    fi
    for seed in 1 2 17; do
        run/w46_sweep 31 "$seed" 0 "${variants[@]}" > "$out/seed$seed.csv" 2> "$out/seed$seed.log"
    done
fi
cp wide_opt/SOURCE.SHA256 "$out/"
find run/opt -path '*/*_wideopt_*/libregion_snn.so' -print0 | sort -z | xargs -0 -r sha256sum > "$out/build.SHA256"
stage done
