#!/usr/bin/env bash
set -euo pipefail
cd /root/snn
root=$PWD
out="$root/run/out/wide_tensor"
mkdir -p "$out"
exec > >(tee "$out/progress.log") 2>&1
export PATH="/usr/local/cuda/bin:${HOME}/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="$root/run/ring:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
stage verify_sources
sha256sum --quiet -c wide_tensor/SOURCE.SHA256
flags=(-O3 -std=c++17 -lineinfo -arch=sm_86 -Xcompiler=-fPIC -Xptxas=-v -DHYBRID_REGION_RESIDENT_CTAS=46 -DHYBRID_REGION_COMPUTE_WARPS=11 -DHYBRID_REGION_MAILBOX_STRIDE_WORDS=1 --maxrregcount=168 -I"$root")
g++ -O3 -std=c++17 wide_tensor/sweep.cpp -ldl -o run/wide_tensord_sweep
declare -A ready=()
declare -A pending=()
prepare() {
    local g=$1 t=$(( $1 / 100 )) groups=$(( $1 % 100 ))
    local dir="$root/run/wide/tensorg$g"
    mkdir -p "$dir"
    nvcc "${flags[@]}" -DHYBRID_REGION_CAPACITY_GROUPS="$groups" -DHYBRID_REGION_CAPACITY_TILES="$t" -c wide_tensor/region_snn.cu -o "$dir/direct.o" > "$out/g$g.direct.ptxas.log" 2>&1
    g++ -O3 -std=c++17 -DHYBRID_REGION_RESIDENT_CTAS=46 -DHYBRID_REGION_COMPUTE_WARPS=11 -DHYBRID_REGION_CAPACITY_GROUPS="$groups" -DHYBRID_REGION_CAPACITY_TILES="$t" -I"$root" wide_tensor/full_lift.cpp -o "$dir/metrics"
    "$dir/metrics" > "$out/g$g.metrics.csv"
    awk -F, 'NR==2 {pass=($11>=.255 && $11<.265 && $12>=.465 && $12<.475 && $13>=3.065 && $13<3.075)} END {exit !pass}' "$out/g$g.metrics.csv"
}
keys=(1312 1314 1316 1408 1410 1510 1512 1514)
for g in "${keys[@]}"; do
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
              nvcc -arch=sm_86 -shared "run/wide/tensorg$g/direct.o" "run/opt/$name/relay.o" -o "run/opt/$name/libregion_snn.so"
            fi
        fi
    done
    jobs=()
    batch=()
}
compile() {
    local name=$1 g=$2 tensor=$3 edge=$4 unroll=$5 early=$6 t=$(( $2 / 100 )) groups=$(( $2 % 100 ))
    local dir="$root/run/opt/$name"
    mkdir -p "$dir"
    nvcc "${flags[@]}" -DHYBRID_REGION_CAPACITY_GROUPS="$groups" -DHYBRID_REGION_CAPACITY_TILES="$t" -DHYBRID_REGION_SHARED_TENSOR_WORDS="$tensor" -DHYBRID_REGION_SHARED_EDGE_WORDS="$edge" -DHYBRID_REGION_SHARED_TENSOR_BIAS=1 -DHYBRID_REGION_TICK_UNROLL="$unroll" -DHYBRID_REGION_MMA_BEFORE_RECEIVE="$early" -DHYBRID_REGION_RELAY_FORWARD_OUTPUT=1 -c wide_tensor/region_relay.cu -o "$dir/relay.o" > "$out/$name.ptxas.log" 2>&1
}
queue() {
    names+=("$1")
    batch+=("$1")
    compile "$@" &
    jobs+=($!)
    if (( ${#jobs[@]} == 6 )); then link_batch; fi
}
stage compile_tensor_shapes
for key in "${keys[@]}"; do
    queue "g${key}_tensor_t0_e0_u4" "$key" 0 0 4 2
    queue "g${key}_tensor_t2_e4_u2" "$key" 2 4 2 2
    queue "g${key}_tensor_t2_e8_u2" "$key" 2 8 2 2
done
queue g1314_tensor_t2_e0_u4 1314 2 0 4 3
queue g1316_tensor_t2_e6_u2 1316 2 6 2 2
queue g1408_tensor_t0_e0_u6 1408 0 0 6 2
queue g1410_tensor_t0_e0_u4_m4 1410 0 0 4 4
link_batch
stage await_light
while ! test -s wide_light.status; do sleep 5; done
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
        if run/wide_tensord_sweep 1 1 1 "reference$g" "$ref" "$name" "$lib" > /dev/null 2> "$out/$name.check.log"; then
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
    run/wide_tensord_sweep 17 1 0 "${variants[@]}" > "$out/screen.csv" 2> "$out/screen.log"
    variants=(w11_recheck "$baseline")
    for g in "${keys[@]}"; do
        mapfile -t best < <(tail -n +2 "$out/screen.csv" | sort -t, -k9,9nr | cut -d, -f1 | grep "^g${g}_tensor_" | sed -n '1p')
        for name in "${best[@]}"; do variants+=("$name" "$root/run/opt/$name/libregion_snn.so"); done
    done
    for name in g16_refine_e2_u4_m4 w12_sched_u4_m4; do
        lib="$root/run/opt/$name/libregion_snn.so"
        if test -f "$lib"; then variants+=("$name" "$lib"); fi
    done
    for seed in 1 2 17; do
        run/wide_tensord_sweep 31 "$seed" 0 "${variants[@]}" > "$out/seed$seed.csv" 2> "$out/seed$seed.log"
    done
fi
cp wide_tensor/SOURCE.SHA256 "$out/"
find run/opt -path '*/*_tensor_*/libregion_snn.so' -print0 | sort -z | xargs -0 -r sha256sum > "$out/build.SHA256"
stage done

