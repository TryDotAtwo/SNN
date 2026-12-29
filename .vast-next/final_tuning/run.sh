#!/usr/bin/env bash
set -euo pipefail
cd /root/snn
root=$PWD
out="$root/run/out/final_tuning"
mkdir -p "$out"
exec > >(tee "$out/progress.log") 2>&1
export PATH="/usr/local/cuda/bin:${HOME}/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="$root/run/ring:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
stage build_final_tuning
sha256sum --quiet -c final_tuning/SOURCE.SHA256
flags=(-O3 -std=c++17 -lineinfo -arch=sm_86 -Xcompiler=-fPIC -Xptxas=-v -DHYBRID_REGION_COMPUTE_WARPS=11 -I"$root")
mkdir -p run/opt/w44
nvcc "${flags[@]}" --maxrregcount=168 -DHYBRID_REGION_LAUNCH_COMPUTE_WARPS=10 -c final_tuning/w44/region_snn.cu -o run/opt/w44/direct.o > "$out/w44_direct.ptxas.log" 2>&1 &
w44=$!
names=()
pids=()
build() {
    local name=$1 warps=$2 cap=$3 early=$4 unroll=$5 overlay=$6
    local dir="$root/run/opt/$name"
    mkdir -p "$dir"
    nvcc "${flags[@]}" --maxrregcount="$cap" -DHYBRID_REGION_LAUNCH_COMPUTE_WARPS="$warps" -DHYBRID_REGION_MMA_BEFORE_RECEIVE="$early" -DHYBRID_REGION_TICK_UNROLL="$unroll" -c "final_tuning/$overlay/region_relay.cu" -o "$dir/relay.o" > "$out/$name.ptxas.log" 2>&1
}
link_batch() {
    for i in "${!pids[@]}"; do
        if wait "${pids[i]}"; then
            local name="${batch[i]}" direct
            case "$name" in
              final_w44_*) wait_w44; direct=run/opt/w44/direct.o ;;
              *) direct=run/w11/direct.o ;;
            esac
            nvcc -arch=sm_86 -shared "$direct" "run/opt/$name/relay.o" -o "run/opt/$name/libregion_snn.so"
        fi
    done
    pids=()
    batch=()
}
wait_w44() {
    if [[ -n "$w44" ]]; then
        wait "$w44"
        w44=
    fi
}
queue() {
    names+=("$1")
    batch+=("$1")
    build "$@" &
    pids+=($!)
    if (( ${#pids[@]} == 6 )); then link_batch; fi
}
for unroll in 5 6 8 10 12; do
    for early in 2 4; do
        queue "final_w40_u${unroll}_e$early" 11 168 "$early" "$unroll" w40
    done
done
for cap in 160 164; do
    queue "final_w40_u4_e2_r$cap" 11 "$cap" 2 4 w40
done
for unroll in 1 2 4 6 8; do
    queue "final_w44_u${unroll}_e2" 10 168 2 "$unroll" w44
done
for unroll in 4 8; do
    queue "final_w44_u${unroll}_e4" 10 168 4 "$unroll" w44
done
link_batch
wait_w44
stage await_aggregate
while ! test -s aggregate.status; do sleep 5; done
stage verify_final_tuning
control="$root/run/w11/libregion_snn.so"
prior="$root/run/opt/refine_u4_e2/libregion_snn.so"
variants=(early4_control "$control" refine_u4_e2 "$prior")
printf 'variant,status\n' > "$out/acceptance.csv"
for name in "${names[@]}"; do
    lib="$root/run/opt/$name/libregion_snn.so"
    if ! test -f "$lib"; then status=compile_failed
    elif grep -Eq '[1-9][0-9]* bytes (stack frame|spill stores|spill loads)' "$out/$name.ptxas.log"; then status=spill
    elif run/sweep 1 1 1 early4_control "$control" "$name" "$lib" > /dev/null 2> "$out/$name.check.log"; then
        variants+=("$name" "$lib")
        status=accepted
    else status=runtime_or_digest_failed
    fi
    printf '%s,%s\n' "$name" "$status" >> "$out/acceptance.csv"
done
stage measure_final_tuning
if (( ${#variants[@]} > 4 )); then
    run/sweep 23 1 0 "${variants[@]}" > "$out/screen.csv" 2> "$out/screen.log"
    mapfile -t best < <(tail -n +2 "$out/screen.csv" | sort -t, -k9,9nr | cut -d, -f1 | grep -E '^final_' | sed -n '1,4p')
    variants=(early4_control "$control" refine_u4_e2 "$prior")
    for name in "${best[@]}"; do variants+=("$name" "$root/run/opt/$name/libregion_snn.so"); done
    for seed in 1 2 17; do
        run/sweep 31 "$seed" 0 "${variants[@]}" > "$out/seed$seed.csv" 2> "$out/seed$seed.log"
    done
fi
cp final_tuning/SOURCE.SHA256 "$out/"
find run/opt -path '*/final_*/libregion_snn.so' -print0 | sort -z | xargs -0 -r sha256sum > "$out/build.SHA256"
stage done
