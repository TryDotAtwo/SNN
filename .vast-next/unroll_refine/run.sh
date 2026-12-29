#!/usr/bin/env bash
set -euo pipefail
cd /root/snn
root=$PWD
out="$root/run/out/unroll_refine"
mkdir -p "$out"
exec > >(tee "$out/progress.log") 2>&1
export PATH="/usr/local/cuda/bin:${HOME}/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="$root/run/ring:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
stage build_unroll_refine
sha256sum --quiet -c unroll_refine/SOURCE.SHA256
flags=(-O3 -std=c++17 -lineinfo -arch=sm_86 -Xcompiler=-fPIC -Xptxas=-v -DHYBRID_REGION_COMPUTE_WARPS=11 -I"$root")
names=()
jobs=()
compile() {
    local name=$1 unroll=$2 early=$3 cap=$4
    local dir="$root/run/opt/$name"
    mkdir -p "$dir"
    if nvcc "${flags[@]}" --maxrregcount="$cap" -DHYBRID_REGION_TICK_UNROLL="$unroll" -DHYBRID_REGION_MMA_BEFORE_RECEIVE="$early" -c unroll_refine/region_relay.cu -o "$dir/relay.o" > "$out/$name.ptxas.log" 2>&1; then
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
for early in 0 1 3 5; do
    queue "refine_u2_e$early" 2 "$early" 168
done
for early in 1 2 3 4; do
    queue "refine_u3_e$early" 3 "$early" 168
done
for early in 1 2 4; do
    queue "refine_u4_e$early" 4 "$early" 168
done
for cap in 160 164; do
    queue "refine_u2_e2_r$cap" 2 2 "$cap"
done
for job in "${jobs[@]}"; do wait "$job"; done
stage await_encoded
while ! test -s encoded.status; do sleep 5; done
stage verify_unroll_refine
control="$root/run/w11/libregion_snn.so"
variants=(early4_control "$control" unroll2_early2 "$root/run/opt/unroll2_early2/libregion_snn.so")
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
stage unroll_refine_speed
if (( ${#variants[@]} > 4 )); then
    run/sweep 23 1 0 "${variants[@]}" > "$out/screen.csv" 2> "$out/screen.log"
    mapfile -t best < <(tail -n +2 "$out/screen.csv" | sort -t, -k9,9nr | cut -d, -f1 | grep -E '^refine_' | sed -n '1,3p')
    variants=(early4_control "$control" unroll2_early2 "$root/run/opt/unroll2_early2/libregion_snn.so")
    for name in "${best[@]}"; do variants+=("$name" "$root/run/opt/$name/libregion_snn.so"); done
    for seed in 1 2 17; do
        run/sweep 31 "$seed" 0 "${variants[@]}" > "$out/seed$seed.csv" 2> "$out/seed$seed.log"
    done
fi
cp unroll_refine/SOURCE.SHA256 "$out/"
find run/opt -path '*/refine_*/libregion_snn.so' -print0 | sort -z | xargs -0 -r sha256sum > "$out/build.SHA256"
stage done
