#!/usr/bin/env bash
set -euo pipefail
cd /root/snn-registers
root=$PWD
export PATH="/usr/local/cuda/bin:${HOME}/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="$root/run/ring:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
mkdir -p run/cta44/src run/out/cta44
exec > >(tee "$root/run/out/cta44/progress.log") 2>&1
cp ./*.cu ./*.cuh ./*.hpp ./region_snn.rs ./warp_wave_stats.rs run/cta44/src/
cp -t run/cta44/src/ cta44/*.cu cta44/*.cuh cta44/*.hpp
cd run/cta44
flags=(-O3 -std=c++17 -lineinfo -arch=sm_86 -Xcompiler=-fPIC -Xptxas=-v --maxrregcount=168 -DHYBRID_REGION_COMPUTE_WARPS=11 -DHYBRID_REGION_LAUNCH_COMPUTE_WARPS=10)
output="$root/run/out/cta44"
nvcc "${flags[@]}" -c src/region_snn.cu -o direct.o > "$output/direct_build.log" 2>&1
cases=(w40_all_weights_register "$root/run/w11/libregion_snn.so" w40_mma4 "$root/run/opt/mma4/libregion_snn.so")
for bias in 1 0; do
  dir="$PWD/bias$bias"
  mkdir -p "$dir"
  nvcc "${flags[@]}" -DHYBRID_REGION_SHARED_TENSOR_BIAS="$bias" -c src/region_relay.cu -o "$dir/relay.o" > "$output/bias${bias}_build.log" 2>&1
  nvcc -arch=sm_86 -shared direct.o "$dir/relay.o" -o "$dir/libregion_snn.so"
  rustc --edition 2024 -D warnings -O src/region_snn.rs -L "native=$dir" -L "native=$root/run/ring" -l dylib=region_snn -l dylib=hybrid_ring -C "link-arg=-Wl,-rpath,$dir:$root/run/ring" -o "$dir/region_snn"
  "$dir/region_snn" --relay --check --ticks 256 > "$output/bias${bias}_check.log" 2>&1
  cases+=("w44_tensor_bias_shared$bias" "$dir/libregion_snn.so")
done
"$root/run/compare" 31 "${cases[@]}" > "$output/ab.csv" 2> "$output/ab.log"
cat "$output/ab.csv"
printf 'done\n'
