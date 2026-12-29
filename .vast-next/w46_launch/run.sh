#!/usr/bin/env bash
set -euo pipefail
cd /root/snn
root=$PWD
out="$root/run/out/w46_same"
mkdir -p "$out" run/opt/w46_same
exec > >(tee "$out/progress.log") 2>&1
export PATH="/usr/local/cuda/bin:${HOME}/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="$root/run/ring:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
stage build_w46_same
sha256sum --quiet -c w46_launch/SOURCE.SHA256
g++ -O3 -std=c++17 w46_launch/sweep.cpp -ldl -o run/w46_sweep
flags=(-O3 -std=c++17 -lineinfo -arch=sm_86 -Xcompiler=-fPIC -Xptxas=-v -DHYBRID_REGION_COMPUTE_WARPS=11 -I"$root")
nvcc "${flags[@]}" --maxrregcount=184 -c w46_launch/region_snn.cu -o run/opt/w46_same/direct.o > "$out/direct.ptxas.log" 2>&1 &
direct=$!
names=()
jobs=()
batch=()
link_batch() {
    for i in "${!jobs[@]}"; do
        if wait "${jobs[i]}"; then
            check_direct
            local path="run/opt/${batch[i]}"
            nvcc -arch=sm_86 -shared run/opt/w46_same/direct.o "$path/relay.o" -o "$path/libregion_snn.so"
        fi
    done
    jobs=()
    batch=()
}
check_direct() {
    if [[ -n "$direct" ]]; then wait "$direct"; direct=; fi
}
build() {
    local name=$1 unroll=$2 early=$3 cap=$4 bias=$5
    local dir="$root/run/opt/$name"
    mkdir -p "$dir"
    nvcc "${flags[@]}" --maxrregcount="$cap" -DHYBRID_REGION_MMA_BEFORE_RECEIVE="$early" -DHYBRID_REGION_TICK_UNROLL="$unroll" -DHYBRID_REGION_SHARED_TENSOR_BIAS="$bias" -c w46_launch/region_relay.cu -o "$dir/relay.o" > "$out/$name.ptxas.log" 2>&1
}
queue() {
    names+=("$1")
    batch+=("$1")
    build "$@" &
    jobs+=($!)
    if (( ${#jobs[@]} == 6 )); then link_batch; fi
}
for cap in 168 176 184; do
    for u in 2 4 6 8; do queue "same46_u${u}_e2_r${cap}_b1" "$u" 2 "$cap" 1; done
done
for early in 0 4; do queue "same46_u6_e${early}_r184_b1" 6 "$early" 184 1; done
for u in 2 4 6; do queue "same46_u${u}_e2_r184_b0" "$u" 2 184 0; done
link_batch
check_direct
stage verify_w46_same
prior="$root/run/selected/libregion_snn.so"
old="$root/run/w11/libregion_snn.so"
w44="$root/run/opt/final_w44_u6_e2/libregion_snn.so"
variants=(w40_u6 "$prior" w44_u6 "$w44")
printf 'variant,status\n' > "$out/acceptance.csv"
for name in "${names[@]}"; do
    lib="$root/run/opt/$name/libregion_snn.so"
    if ! test -f "$lib"; then status=compile_failed
    elif grep -Eq '[1-9][0-9]* bytes (stack frame|spill stores|spill loads)' "$out/$name.ptxas.log"; then status=spill
    elif run/w46_sweep 1 1 1 early4_control "$old" "$name" "$lib" > /dev/null 2> "$out/$name.check.log"; then
        variants+=("$name" "$lib")
        status=accepted
    else status=runtime_or_digest_failed
    fi
    printf '%s,%s\n' "$name" "$status" >> "$out/acceptance.csv"
done
stage measure_w46_same
if (( ${#variants[@]} > 4 )); then
    run/w46_sweep 21 1 0 "${variants[@]}" > "$out/screen.csv" 2> "$out/screen.log"
    mapfile -t best < <(tail -n +2 "$out/screen.csv" | sort -t, -k9,9nr | cut -d, -f1 | grep -E '^same46_' | sed -n '1,3p')
    variants=(w40_u6 "$prior" w44_u6 "$w44")
    for name in "${best[@]}"; do variants+=("$name" "$root/run/opt/$name/libregion_snn.so"); done
    for seed in 1 2 17; do
        run/w46_sweep 31 "$seed" 0 "${variants[@]}" > "$out/seed$seed.csv" 2> "$out/seed$seed.log"
    done
    name="${best[0]}"
    LD_LIBRARY_PATH="$root/run/opt/$name:$LD_LIBRARY_PATH" run/w11/region_snn --relay --poll 1 --exchange-controls --ticks 30000 --samples 13 --seed 2 > "$out/$name.exchange.csv"
fi
cp w46_launch/SOURCE.SHA256 "$out/"
find run/opt -path '*/same46_*/libregion_snn.so' -print0 | sort -z | xargs -0 -r sha256sum > "$out/build.SHA256"
stage done
