#!/usr/bin/env bash
set -euo pipefail
cd /root/snn
root=$PWD
out="$root/run/out/desktop_release"
mkdir -p "$out" run/desktop
exec > >(tee "$out/progress.log") 2>&1
export PATH="/usr/local/cuda/bin:${HOME}/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="$root/run/ring:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
stage build_desktop_release
sha256sum --quiet -c desktop_release/SOURCE.SHA256
flags=(-O3 -std=c++17 -lineinfo -arch=sm_86 -Xcompiler=-fPIC -Xptxas=-v --maxrregcount=168 -DHYBRID_REGION_RESIDENT_CTAS=46 -I"$root")
nvcc "${flags[@]}" -DHYBRID_REGION_COMPUTE_WARPS=11 -c desktop_release/region_snn.cu -o run/desktop/direct.o > "$out/direct.ptxas.log" 2>&1 & a=$!
nvcc "${flags[@]}" -DHYBRID_REGION_COMPUTE_WARPS=11 -c desktop_release/region_relay.cu -o run/desktop/relay.o > "$out/relay.ptxas.log" 2>&1 & b=$!
mkdir -p run/desktop46/native10
nvcc "${flags[@]}" -DHYBRID_REGION_COMPUTE_WARPS=10 -c desktop_release/region_snn.cu -o run/desktop46/native10/direct.o > "$out/w10_direct.ptxas.log" 2>&1 & c=$!
pids=()
for u in 1 2 4; do
    nvcc "${flags[@]}" -DHYBRID_REGION_COMPUTE_WARPS=10 -DHYBRID_REGION_TICK_UNROLL="$u" -c desktop_release/region_relay.cu -o "run/desktop46/native10/u$u.o" > "$out/w10_u$u.ptxas.log" 2>&1 &
    pids+=($!)
done
wait "$a"; wait "$b"
nvcc -arch=sm_86 -shared run/desktop/direct.o run/desktop/relay.o -o run/desktop/libregion_snn.so
rustc --edition 2024 -D warnings -O region_snn.rs -L "native=$root/run/desktop" -L "native=$root/run/ring" -l dylib=region_snn -l dylib=hybrid_ring -C "link-arg=-Wl,-rpath,$root/run/desktop:$root/run/ring" -o run/desktop/region_snn
nvcc "${flags[@]}" -DHYBRID_REGION_COMPUTE_WARPS=11 desktop_release/tests/region_singleton_pulse.cu run/desktop/relay.o -L "$root/run/ring" -lhybrid_ring -Xlinker=-rpath -Xlinker="$root/run/ring" -o run/desktop/region_singleton_pulse > "$out/pulse_build.log" 2>&1
wait "$c"
for idx in "${!pids[@]}"; do
    if wait "${pids[$idx]}"; then
        u=(1 2 4)
        key="${u[$idx]}"
        mkdir -p "run/desktop46/native10/u$key"
        nvcc -arch=sm_86 -shared run/desktop46/native10/direct.o "run/desktop46/native10/u$key.o" -o "run/desktop46/native10/u$key/libregion_snn.so"
    fi
done
stage await_desktop_alternatives
while ! test -s w46_alternatives.status; do sleep 5; done
stage validate_desktop_release
lib="$root/run/desktop/libregion_snn.so"
prior="$root/run/opt/desktop11_u1_e2_r168_b1/libregion_snn.so"
run/w46_sweep 1 1 1 desktop11_u1 "$prior" desktop46 "$lib" > "$out/control.csv" 2> "$out/control.log"
run/desktop/region_snn --relay --check --ticks 256 > "$out/route_check.log" 2>&1
run/desktop/region_singleton_pulse > "$out/pulse.log" 2>&1
variants=(w40_u6 "$root/run/selected/libregion_snn.so" desktop46 "$lib" desktop11_u2 "$root/run/opt/desktop11_u2_e2_r168_b1/libregion_snn.so" desktop11_u4_e4 "$root/run/opt/desktop11_u4_e4_r168_b1/libregion_snn.so")
if test -f "$root/run/opt/rotated_r168/libregion_snn.so" && test -f run/out/w46_alternatives/seed1.csv && grep -q '^rotated_r168,' run/out/w46_alternatives/seed1.csv; then variants+=(same_graph46 "$root/run/opt/rotated_r168/libregion_snn.so"); fi
w10=()
for u in 1 2 4; do
    candidate="$root/run/desktop46/native10/u$u/libregion_snn.so"
    if test -f "$candidate" && run/w46_sweep 1 1 1 "native10_u$u" "$candidate" "native10_u${u}_check" "$candidate" > /dev/null 2> "$out/w10_u$u.check.log"; then
        w10+=("native10_u$u" "$candidate")
    fi
done
if (( ${#w10[@]} > 0 )); then
    run/w46_sweep 17 4 0 "${variants[@]:0:2}" "${w10[@]}" > "$out/w10_screen.csv" 2> "$out/w10_screen.log"
    best10=$(sort -t, -k9,9nr "$out/w10_screen.csv" | cut -d, -f1 | grep '^native10_' | sed -n '1p')
    if [[ -n "$best10" ]]; then variants+=("$best10" "$root/run/desktop46/native10/${best10#native10_}/libregion_snn.so"); fi
fi
stage timing_desktop_release
for seed in 1 2 17; do
    run/w46_sweep 31 "$seed" 0 "${variants[@]}" > "$out/seed$seed.csv" 2> "$out/seed$seed.log"
done
run/desktop/region_snn --relay --poll 1 --exchange-controls --ticks 30000 --samples 31 --seed 2 > "$out/exchange.csv"
stage sanitize_desktop_release
for tool in memcheck synccheck; do
    compute-sanitizer --tool "$tool" --error-exitcode=99 run/desktop/region_snn --relay --poll 1 --ticks 1001 --samples 1 > "$out/$tool.log" 2>&1
done
ncu --clock-control none --cache-control none --kernel-name-base mangled --kernel-name 'regex:kernelILb0ELb1EE' --launch-count 1 --metrics smsp__issue_active.avg.pct_of_peak_sustained_active,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct --force-overwrite --export "$out/ncu" run/desktop/region_snn --relay --poll 1 --ticks 30000 --profile > "$out/ncu.log" 2>&1 || true
nvidia-smi -q -d PERFORMANCE,CLOCK,POWER > "$out/gpu_after.txt"
cp desktop_release/SOURCE.SHA256 "$out/"
sha256sum "$lib" run/desktop/{region_snn,region_singleton_pulse} > "$out/build.SHA256"
stage done
