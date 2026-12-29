#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p run/out run/log
root=$PWD
exec > >(tee "$root/run/out/progress.log") 2>&1
export PATH="/usr/local/cuda/bin:${HOME}/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
stage preflight
sha256sum -c SOURCE.SHA256
nvidia-smi --query-gpu=name,driver_version,pci.bus_id,compute_cap,memory.total,power.limit,clocks.max.sm --format=csv > run/out/gpu.csv
test "$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)" -eq 1
grep -Eq 'RTX 3070,' run/out/gpu.csv
nvcc --version > run/out/compiler.log
if ! command -v rustc >/dev/null; then
  curl --proto '=https' --tlsv1.2 --fail --silent --show-error https://sh.rustup.rs |
    timeout 240 sh -s -- -y --profile minimal --default-toolchain 1.91.1
fi
rustc --version >> run/out/compiler.log
g++ --version | head -n 1 >> run/out/compiler.log
df -h . >> run/out/compiler.log
stage build
flags=(-O3 -std=c++17 -lineinfo -arch=sm_86 -Xcompiler=-fPIC -Xptxas=-v)
mkdir -p run/ring run/w11 run/w12 run/opt
for entry in host:168 diagnostics:160 fast:168 relay:168; do
  name=${entry%:*}
  nvcc "${flags[@]}" --maxrregcount="${entry#*:}" -DHYBRID_RING_PAIRED_PORTS=0 -c "hybrid_ring_$name.cu" -o "run/ring/$name.o" >"run/log/ring_$name.log" 2>&1 &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
nvcc -arch=sm_86 -shared run/ring/host.o run/ring/diagnostics.o run/ring/fast.o run/ring/relay.o -o run/ring/libhybrid_ring.so
build_shape() {
  local w=$1 cap=$2 path="run/w$1"
  nvcc "${flags[@]}" --maxrregcount=168 -DHYBRID_REGION_COMPUTE_WARPS="$w" -c region_snn.cu -o "$path/direct.o" > "$path/direct.log" 2>&1 &
  local direct=$!
  nvcc "${flags[@]}" --maxrregcount="$cap" -DHYBRID_REGION_COMPUTE_WARPS="$w" -c region_relay.cu -o "$path/relay.o" > "$path/relay.log" 2>&1 &
  local relay=$!
  wait "$direct"; wait "$relay"
  nvcc -arch=sm_86 -shared "$path/direct.o" "$path/relay.o" -o "$path/libregion_snn.so"
  rustc --edition 2024 -D warnings -O region_snn.rs -L "native=$root/$path" -L "native=$root/run/ring" -l dylib=region_snn -l dylib=hybrid_ring -C "link-arg=-Wl,-rpath,$root/$path:$root/run/ring" -o "$path/region_snn"
  g++ -O3 -std=c++17 -DHYBRID_REGION_COMPUTE_WARPS="$w" results/region_graph/full_lift.cpp -o "$path/metrics"
  "$path/metrics" > "run/out/w${w}_geometry.csv"
  cp "$path/relay.log" "run/out/w${w}_build.log"
}
build_shape 11 168 & w11=$!
build_shape 12 128 & w12=$!
wait "$w11"; wait "$w12"
g++ -O3 -std=c++17 compare.cpp -ldl -o run/compare
export LD_LIBRARY_PATH="$root/run/ring:$LD_LIBRARY_PATH"
stage smoke
for w in 11 12; do run/w"$w"/region_snn --relay --check --ticks 128 > "run/out/w${w}_check.log" 2>&1; done
stage benchmark
run/compare 31 w12_original "$root/run/w12/libregion_snn.so" w11_all_registers "$root/run/w11/libregion_snn.so" > run/out/ab.csv 2> run/out/ab.log
for seed in 1 2; do
  run/w11/region_snn --relay --poll 1 --exchange-controls --register-baseline --ticks 30000 --samples 21 --seed "$seed" > "run/out/w11_seed${seed}.csv"
done
stage alternatives
cases=(w11_mma2 "$root/run/w11/libregion_snn.so")
for m in 1 3 4; do
  dir="$root/run/opt/mma$m"
  mkdir -p "$dir"
  nvcc "${flags[@]}" --maxrregcount=168 -DHYBRID_REGION_COMPUTE_WARPS=11 -DHYBRID_REGION_MMA_BEFORE_RECEIVE="$m" -c region_relay.cu -o "$dir/relay.o" > "run/out/mma${m}_build.log" 2>&1
  nvcc -arch=sm_86 -shared run/w11/direct.o "$dir/relay.o" -o "$dir/libregion_snn.so"
  cases+=("w11_mma$m" "$dir/libregion_snn.so")
done
dir="$root/run/opt/fused"
mkdir -p "$dir"
if nvcc "${flags[@]}" --maxrregcount=168 -DHYBRID_REGION_COMPUTE_WARPS=11 -DHYBRID_REGION_MMA_BEFORE_RECEIVE=0 -DHYBRID_REGION_SHARED_TENSOR_BIAS=1 -I. -c fused/region_relay.cu -o "$dir/relay.o" > run/out/fused_build.log 2>&1; then
  nvcc -arch=sm_86 -shared run/w11/direct.o "$dir/relay.o" -o "$dir/libregion_snn.so"
  cases+=(w11_fused "$dir/libregion_snn.so")
fi
run/compare 31 "${cases[@]}" > run/out/schedule.csv 2> run/out/schedule.log
stage nsight
ncu_path=$(command -v ncu || find /opt/nvidia -path '*/ncu' -type f -print -quit 2>/dev/null || true)
if test -x "$ncu_path"; then
  metrics=gpu__time_duration.sum,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,smsp__issue_active.avg.pct_of_peak_sustained_active,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_wait_per_warp_active.pct,smsp__inst_executed.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sectors_op_read.sum,lts__t_sectors_op_write.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum
  for w in 11 12; do
    if "$ncu_path" --clock-control none --cache-control none --kernel-name-base mangled --kernel-name 'regex:kernelILb0ELb1EE' --launch-count 1 --metrics "$metrics" --force-overwrite --export "run/out/w${w}_relay" run/w"$w"/region_snn --relay --poll 1 --ticks 30000 --profile > "run/out/w${w}_nsight.log" 2>&1 &&
      test -f "run/out/w${w}_relay.ncu-rep"; then
      "$ncu_path" --import "run/out/w${w}_relay.ncu-rep" --page details --csv --print-units base > "run/out/w${w}_counters.csv"
    fi
  done
else
  printf '%s\n' 'Nsight Compute executable absent from the CUDA image' > run/out/nsight_missing.log
fi
cp SOURCE.SHA256 run/out/
sha256sum run/w*/libregion_snn.so >> run/out/build.SHA256
stage done
