#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p run/{out,log,ring,w12,w11}
root=$PWD
exec > >(tee "$root/run/out/progress.log") 2>&1
export PATH="/usr/local/cuda/bin:${HOME}/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="$root/run/ring:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
stage preflight
sha256sum --quiet -c SOURCE.SHA256
nvidia-smi --query-gpu=name,uuid,driver_version,pci.bus_id,compute_cap,memory.total,power.limit,clocks.max.sm,clocks.max.memory --format=csv > run/out/gpu.csv
grep -Eq '^NVIDIA GeForce RTX 3070,' run/out/gpu.csv
test "$(wc -l < run/out/gpu.csv)" -eq 2
nvidia-smi -q -d PERFORMANCE,CLOCK,POWER > run/out/gpu_before.txt
nvcc --version > run/out/compiler.log
if ! command -v rustc >/dev/null; then
  curl --proto '=https' --tlsv1.2 --fail --silent --show-error https://sh.rustup.rs | timeout 240 sh -s -- -y --profile minimal --default-toolchain 1.91.1
fi
rustc --version >> run/out/compiler.log
g++ -dumpfullversion >> run/out/compiler.log
stage build
flags=(-O3 -std=c++17 -lineinfo -arch=sm_86 -Xcompiler=-fPIC -Xptxas=-v)
for entry in host:168 diagnostics:160 fast:168 relay:168; do
  name=${entry%:*}
  nvcc "${flags[@]}" --maxrregcount="${entry#*:}" -DHYBRID_RING_PAIRED_PORTS=0 -c "hybrid_ring_$name.cu" -o "run/ring/$name.o" >"run/log/ring_$name.log" 2>&1 &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
nvcc -arch=sm_86 -shared run/ring/{host,diagnostics,fast,relay}.o -o run/ring/libhybrid_ring.so
build_shape() {
  local w=$1 cap=$2 path="run/w$1"
  local opt=()
  if ((w == 11)); then opt=(-DHYBRID_REGION_MMA_BEFORE_RECEIVE=4); fi
  nvcc "${flags[@]}" --maxrregcount=168 -DHYBRID_REGION_COMPUTE_WARPS="$w" -c region_snn.cu -o "$path/direct.o" > "$path/direct.log" 2>&1 &
  local direct=$!
  nvcc "${flags[@]}" --maxrregcount="$cap" -DHYBRID_REGION_COMPUTE_WARPS="$w" "${opt[@]}" -c region_relay.cu -o "$path/relay.o" > "$path/relay.log" 2>&1 &
  local relay=$!
  wait "$direct"; wait "$relay"
  nvcc -arch=sm_86 -shared "$path/direct.o" "$path/relay.o" -o "$path/libregion_snn.so"
  rustc --edition 2024 -D warnings -O region_snn.rs -L "native=$root/$path" -L "native=$root/run/ring" -l dylib=region_snn -l dylib=hybrid_ring -C "link-arg=-Wl,-rpath,$root/$path:$root/run/ring" -o "$path/region_snn"
  cp "$path/relay.log" "run/out/w${w}_build.log"
}
build_shape 11 168 & w11=$!
build_shape 12 128 & w12=$!
g++ -O3 -std=c++17 compare.cpp -ldl -o run/compare &
bench_compiler=$!
wait "$w11"; wait "$w12"; wait "$bench_compiler"
stage baseline
for w in 11 12; do run/w"$w"/region_snn --relay --check --ticks 128 > "run/out/w${w}_check.log" 2>&1; done
run/compare 31 w12_original "$root/run/w12/libregion_snn.so" w11_mma4 "$root/run/w11/libregion_snn.so" > run/out/baseline.csv 2> run/out/baseline.log
run/w11/region_snn --relay --poll 1 --exchange-controls --register-baseline --ticks 30000 --samples 31 --seed 2 > run/out/baseline_seed2.csv
cp SOURCE.SHA256 run/out/
sha256sum run/w*/libregion_snn.so > run/out/build.SHA256
stage hardware
ncu --clock-control none --cache-control none --kernel-name-base mangled --kernel-name 'regex:kernelILb0ELb1EE' --launch-count 1 --metrics smsp__issue_active.avg.pct_of_peak_sustained_active,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct --force-overwrite --export run/out/w11_ncu run/w11/region_snn --relay --poll 1 --ticks 30000 --profile > run/out/ncu.log 2>&1 || true
stage done
