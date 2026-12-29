#!/usr/bin/env bash
set -euo pipefail
cd /root/snn
root=$PWD
out="$root/run/out/partial_bias"
mkdir -p "$out"
exec > >(tee "$out/progress.log") 2>&1
export PATH="/usr/local/cuda/bin:${HOME}/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="$root/run/ring:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
stage build_partial_bias
sha256sum --quiet -c partial_bias/SOURCE.SHA256
flags=(-O3 -std=c++17 -lineinfo -arch=sm_86 -Xcompiler=-fPIC -Xptxas=-v -DHYBRID_REGION_COMPUTE_WARPS=11 -I"$root")
names=()
jobs=()
compile() {
    local name=$1 count=$2 unroll=$3 early=$4 cap=$5
    local dir="$root/run/opt/$name"
    mkdir -p "$dir"
    if nvcc "${flags[@]}" --maxrregcount="$cap" -DHYBRID_REGION_SHARED_TENSOR_BIAS_TILES="$count" -DHYBRID_REGION_TICK_UNROLL="$unroll" -DHYBRID_REGION_MMA_BEFORE_RECEIVE="$early" -c partial_bias/region_relay.cu -o "$dir/relay.o" > "$out/$name.ptxas.log" 2>&1; then
        nvcc -arch=sm_86 -shared "$root/run/w11/direct.o" "$dir/relay.o" -o "$dir/libregion_snn.so"
    fi
}
queue() {
    names+=("$1")
    compile "$@" &
    jobs+=($!)
    if (( ${#jobs[@]} == 6 )); then
        for job in "${jobs[@]}"; do wait "$job"; done
        jobs=()
    fi
}
for count in 4 6 8 9 10 11; do
    for unroll in 4 6; do
        queue "pb_c${count}_u$unroll" "$count" "$unroll" 2 168
    done
done
for job in "${jobs[@]}"; do wait "$job"; done
stage await_aggregate_v2
while ! test -s aggregate_v2.status; do sleep 5; done
stage verify_partial_bias
control="$root/run/w11/libregion_snn.so"
variants=(early4_control "$control" final_w40_u6_e2 "$root/run/opt/final_w40_u6_e2/libregion_snn.so")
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
stage partial_bias_speed
if (( ${#variants[@]} > 4 )); then
    run/sweep 23 1 0 "${variants[@]}" > "$out/screen.csv" 2> "$out/screen.log"
    mapfile -t best < <(tail -n +2 "$out/screen.csv" | sort -t, -k9,9nr | cut -d, -f1 | grep -E '^pb_' | sed -n '1,3p')
    variants=(early4_control "$control" final_w40_u6_e2 "$root/run/opt/final_w40_u6_e2/libregion_snn.so")
    for name in "${best[@]}"; do variants+=("$name" "$root/run/opt/$name/libregion_snn.so"); done
    for seed in 1 2 17; do
        run/sweep 31 "$seed" 0 "${variants[@]}" > "$out/seed$seed.csv" 2> "$out/seed$seed.log"
    done
fi
cp partial_bias/SOURCE.SHA256 "$out/"
find run/opt -path '*/pb_*/libregion_snn.so' -print0 | sort -z | xargs -0 -r sha256sum > "$out/build.SHA256"
stage done
