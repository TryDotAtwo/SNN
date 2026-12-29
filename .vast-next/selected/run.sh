#!/usr/bin/env bash
set -euo pipefail
cd /root/snn
root=$PWD
out="$root/run/out/selected"
mkdir -p "$out" run/selected
exec > >(tee "$out/progress.log") 2>&1
export PATH="/usr/local/cuda/bin:${HOME}/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="$root/run/ring:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
stage build_selected
sha256sum --quiet -c selected/SOURCE.SHA256
flags=(-O3 -std=c++17 -lineinfo -arch=sm_86 -Xcompiler=-fPIC -Xptxas=-v -DHYBRID_REGION_COMPUTE_WARPS=11 --maxrregcount=168 -I"$root")
nvcc "${flags[@]}" -c selected/region_relay.cu -o run/selected/relay.o > "$out/build.ptxas.log" 2>&1
if grep -Eq '[1-9][0-9]* bytes (stack frame|spill stores|spill loads)' "$out/build.ptxas.log"; then
    echo 'unexpected local memory in selected build' >&2; exit 7
fi
nvcc -arch=sm_86 -shared run/w11/direct.o run/selected/relay.o -o run/selected/libregion_snn.so
control="$root/run/w11/libregion_snn.so"
selected_lib="$root/run/selected/libregion_snn.so"
variants=(early4_control "$control" selected_u6 "$selected_lib" refine_u4_e2 "$root/run/opt/refine_u4_e2/libregion_snn.so")
rustc --edition 2024 -D warnings -O region_snn.rs -L "native=$root/run/selected" -L "native=$root/run/ring" -l dylib=region_snn -l dylib=hybrid_ring -C "link-arg=-Wl,-rpath,$root/run/selected:$root/run/ring" -o run/selected/region_snn
kernel=_ZN10region_snn6kernelILb0ELb1EEEvPKfPKjPjPfS5_jiS5_S5_
cuobjdump -sass -fun "$kernel" "$selected_lib" > "$out/sass.txt"
cuobjdump -sass -fun "$kernel" run/opt/final_w40_u6_e2/libregion_snn.so > "$out/experimental_sass.txt"
grep -E '^[[:blank:]]*/\*[[:xdigit:]]{4,8}\*/' "$out/sass.txt" > "$out/selected.sass.instructions"
grep -E '^[[:blank:]]*/\*[[:xdigit:]]{4,8}\*/' "$out/experimental_sass.txt" > "$out/experimental.sass.instructions"
cmp "$out/selected.sass.instructions" "$out/experimental.sass.instructions" > "$out/sass.compare.log" 2>&1 || true
sha256sum "$out/"*.sass.instructions > "$out/sass.SHA256"
stage await_partial_bias
while ! test -s partial_bias.status; do sleep 5; done
stage accept_selected
run/sweep 1 1 1 early4_control "$control" selected_u6 "$selected_lib" > "$out/control.csv" 2> "$out/control.log"
run/selected/region_snn --relay --check --ticks 256 > "$out/route_check.log" 2>&1
for seed in 1 2 17; do
    run/sweep 31 "$seed" 0 "${variants[@]}" > "$out/seed$seed.csv" 2> "$out/seed$seed.log"
done
run/selected/region_snn --relay --poll 1 --exchange-controls --ticks 30000 --samples 31 --seed 2 > "$out/exchange.csv"
for tool in memcheck synccheck; do
    compute-sanitizer --tool "$tool" --error-exitcode=99 run/selected/region_snn --relay --poll 1 --ticks 1001 --samples 1 > "$out/$tool.log" 2>&1
done
ncu --clock-control none --cache-control none --kernel-name-base mangled --kernel-name 'regex:kernelILb0ELb1EE' --launch-count 1 --metrics smsp__issue_active.avg.pct_of_peak_sustained_active,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct --force-overwrite --export "$out/ncu" run/selected/region_snn --relay --poll 1 --ticks 30000 --profile > "$out/ncu.log" 2>&1 || true
nvidia-smi -q -d PERFORMANCE,CLOCK,POWER > "$out/gpu_after.txt"
cp selected/SOURCE.SHA256 "$out/"
sha256sum "$selected_lib" run/selected/region_snn > "$out/build.SHA256"
stage done
