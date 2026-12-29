#!/usr/bin/env bash
set -euo pipefail
cd /root/snn
root=$PWD
out="$root/run/out/layout"
mkdir -p "$out"
exec > >(tee "$out/progress.log") 2>&1
export PATH="/usr/local/cuda/bin:${HOME}/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="$root/run/ring:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
stage build_layout
sha256sum --quiet -c layout/SOURCE.SHA256
g++ -O3 -std=c++17 layout/sweep.cpp -ldl -o run/layout_sweep
flags=(-O3 -std=c++17 -lineinfo -arch=sm_86 -Xcompiler=-fPIC -Xptxas=-v -DHYBRID_REGION_COMPUTE_WARPS=11 --maxrregcount=168 -I"$root")
color="$root/layout/color"
mkdir -p run/opt/color; 
nvcc "${flags[@]}" -DHYBRID_REGION_COLOR_MIRRORS=1 -c "$color/region_snn.cu" -o run/opt/color/direct.o > "$out/color_direct.ptxas.log" 2>&1 &
direct=$!
controls=(early4_control "$root/run/w11/libregion_snn.so")
if test -s run/out/opt/final_seed1.csv; then
    next=$(awk -F, 'FNR>1 && $1 !~ /^early4_control|^service_idle/ { sum[$1]+=$9 } END {for(x in sum) print x,sum[x]}' run/out/opt/final_seed{1,2,17}.csv | sort -k2,2nr | sed -n '1p' | cut -d" " -f1)
    if test -n "$next" && test -f "run/opt/$next/libregion_snn.so"; then controls+=("$next" "$root/run/opt/$next/libregion_snn.so"); fi
fi
jobs=()
compile_relay() {
    local name=$1 source=$2 direct_obj=$3 early=$4
    shift 4
    local dir="$root/run/opt/$name"
    mkdir -p "$dir"
    if nvcc "${flags[@]}" -DHYBRID_REGION_MMA_BEFORE_RECEIVE="$early" "$@" -c "$source" -o "$dir/relay.o" > "$out/$name.ptxas.log" 2>&1; then
        nvcc -arch=sm_86 -shared "$direct_obj" "$dir/relay.o" -o "$dir/libregion_snn.so"
    fi
}
for early in 2 4 6 8; do
    compile_relay "unroll2_early$early" "$root/layout/unroll/region_relay.cu" "$root/run/w11/direct.o" "$early" -DHYBRID_REGION_TICK_UNROLL=2 &
    jobs+=($!)
done
wait "$direct"
for early in 2 4 6 8; do
    compile_relay "color_early$early" "$color/region_relay.cu" "$root/run/opt/color/direct.o" "$early" -DHYBRID_REGION_COLOR_MIRRORS=1 &
    jobs+=($!)
done
for j in "${jobs[@]}"; do wait "$j"; done
stage verify_layout
variants=("${controls[@]}")
printf 'variant,status\n' > "$out/acceptance.csv"
for family in unroll2 color; do
  for early in 2 4 6 8; do
    name="${family}_early$early"
    lib="$root/run/opt/$name/libregion_snn.so"
    if ! test -f "$lib"; then status=compile_failed
    elif grep -Eq '[1-9][0-9]* bytes (stack frame|spill stores|spill loads)' "$out/$name.ptxas.log"; then status=spill
    elif run/layout_sweep 1 1 1 "${controls[@]:0:2}" "$name" "$lib" > /dev/null 2> "$out/$name.check.log"; then
        variants+=("$name" "$lib")
        status=accepted
    else status=runtime_or_digest_failed
    fi
    printf '%s,%s\n' "$name" "$status" >> "$out/acceptance.csv"
  done
done
stage layout_speed
for seed in 1 2 17; do 
    run/layout_sweep 31 "$seed" 0 "${variants[@]}" > "$out/seed$seed.csv" 2> "$out/seed$seed.log"
done
cp layout/SOURCE.SHA256 "$out/"
find run/opt \( -path '*/color_*/libregion_snn.so' -o -path '*/unroll2_*/libregion_snn.so' \) -print0 | sort -z | xargs -0 -r sha256sum > "$out/build.SHA256"
stage done
