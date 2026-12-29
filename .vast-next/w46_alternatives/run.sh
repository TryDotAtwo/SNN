#!/usr/bin/env bash
set -euo pipefail
cd /root/snn
root=$PWD
out="$root/run/out/w46_alternatives"
mkdir -p "$out"
exec > >(tee "$out/progress.log") 2>&1
export PATH="/usr/local/cuda/bin:${HOME}/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="$root/run/ring:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
sha256sum --quiet -c w46_alternatives/SOURCE.SHA256
flags=(-O3 -std=c++17 -lineinfo -arch=sm_86 -Xcompiler=-fPIC -Xptxas=-v -DHYBRID_REGION_COMPUTE_WARPS=11 -I"$root")
build() {
    local name=$1 source=$2 cap=$3
    shift 3
    local dir="$root/run/opt/$name"
    mkdir -p "$dir"
    nvcc "${flags[@]}" --maxrregcount="$cap" "$@" -c "w46_alternatives/$source/region_snn.cu" -o "$dir/direct.o" > "$out/$name.direct.ptxas.log" 2>&1 &
    local direct=$!
    nvcc "${flags[@]}" --maxrregcount="$cap" "$@" -c "w46_alternatives/$source/region_relay.cu" -o "$dir/relay.o" > "$out/$name.relay.ptxas.log" 2>&1
    wait "$direct"
    nvcc -arch=sm_86 -shared "$dir/direct.o" "$dir/relay.o" -o "$dir/libregion_snn.so"
}
build aligned_min aligned 168 & a=$!
build aligned_bounded aligned 168 -DHYBRID_REGION_ALIGNED_MIN_SUBBLOCK_WARPS=5 & b=$!
build rotated_r184 rotated 184 & c=$!
build rotated_r168 rotated 168 & d=$!
for pid in "$a" "$b" "$c" "$d"; do wait "$pid" || true; done
while ! test -s desktop46.status; do sleep 5; done
base="$root/run/selected/libregion_snn.so"
variants=(w40_u6 "$base")
if test -s run/out/w46_same/seed1.csv; then
    same=$(sort -t, -k9,9nr run/out/w46_same/seed1.csv | cut -d, -f1 | grep '^same46' | sed -n '1p')
    if [[ -n "$same" ]]; then variants+=("$same" "$root/run/opt/$same/libregion_snn.so"); fi
fi
for name in aligned_min aligned_bounded rotated_r184 rotated_r168; do
    lib="$root/run/opt/$name/libregion_snn.so"
    if test -f "$lib" && run/w46_sweep 1 1 1 w40_u6 "$base" "$name" "$lib" > /dev/null 2> "$out/$name.check.log"; then
        variants+=("$name" "$lib")
    fi
done
for seed in 1 2 17; do
    run/w46_sweep 31 "$seed" 0 "${variants[@]}" > "$out/seed$seed.csv" 2> "$out/seed$seed.log"
done
cp w46_alternatives/SOURCE.SHA256 "$out/"
