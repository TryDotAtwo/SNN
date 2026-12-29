#!/usr/bin/env bash
set -euo pipefail
cd /root/snn
root=$PWD
mkdir -p run/opt run/out/opt
exec > >(tee "$root/run/out/opt/progress.log") 2>&1
export PATH="/usr/local/cuda/bin:${HOME}/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="$root/run/ring:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
stage preflight
sha256sum --quiet -c sweep/SOURCE.SHA256
g++ -O3 -std=c++17 sweep/sweep.cpp -ldl -o run/sweep
flags=(-O3 -std=c++17 -lineinfo -arch=sm_86 -Xcompiler=-fPIC -Xptxas=-v -DHYBRID_REGION_COMPUTE_WARPS=11 -I"$root")
jobs=()
build() {
    local name=$1 source=$2 cap=$3 early=$4
    shift 4
    local dir="$root/run/opt/$name"
    mkdir -p "$dir"
    if nvcc "${flags[@]}" --maxrregcount="$cap" -DHYBRID_REGION_MMA_BEFORE_RECEIVE="$early" "$@" -c "$source" -o "$dir/relay.o" > "run/out/opt/$name.ptxas.log" 2>&1; then
        nvcc -arch=sm_86 -shared "$root/run/w11/direct.o" "$dir/relay.o" -o "$dir/libregion_snn.so"
    fi
}
queue() {
    build "$@" &
    jobs+=($!)
    if (( ${#jobs[@]} == 6 )); then
        for job in "${jobs[@]}"; do wait "$job"; done
        jobs=()
    fi
}
stage build_sweep
run_names=()
for m in 0 1 2 3 5 6 7 8 10 12; do
    name="early$m"
    queue "$name" region_relay.cu 168 "$m"
    run_names+=("$name")
done
for cap in 160 164; do
    name="early4_r$cap"
    queue "$name" region_relay.cu "$cap" 4
    run_names+=("$name")
done
for ns in 32 64 128; do
    name="service_idle$ns"
    queue "$name" region_relay.cu 168 4 -DHYBRID_REGION_RELAY_IDLE_NS="$ns"
    run_names+=("$name")
done
for n in 1 2; do
    name="mma_lead$n"
    queue "$name" sweep/reg_schedule/region_relay.cu 168 4 -DHYBRID_REGION_MMA_LOOKAHEAD="$n"
    run_names+=("$name")
done
for bias in 0 1; do
    for fuse in 0 1; do
        for early in 0 2 4; do
            name="pack_b${bias}_f${fuse}_e$early"
            queue "$name" sweep/pack128/region_relay.cu 168 "$early" -DHYBRID_REGION_SHARED_TENSOR_BIAS="$bias" -DHYBRID_REGION_PACK_TENSOR_SPIKES=1 -DHYBRID_REGION_FUSE_CUDA_UPDATE="$fuse"
            run_names+=("$name")
        done
    done
done
for job in "${jobs[@]}"; do wait "$job"; done
stage verify_candidates
control="$root/run/w11/libregion_snn.so"
variants=(early4_control "$control")
printf 'variant,status\n' > run/out/opt/acceptance.csv
for name in "${run_names[@]}"; do
    lib="$root/run/opt/$name/libregion_snn.so"
    log="run/out/opt/$name.ptxas.log"
    if ! test -f "$lib"; then
        status=compile_failed
    elif grep -Eq '[1-9][0-9]* bytes (stack frame|spill stores|spill loads)' "$log"; then
        status=spill
    elif run/sweep 1 1 1 early4_control "$control" "$name" "$lib" > /dev/null 2> "run/out/opt/$name.check.log"; then
        variants+=("$name" "$lib")
        status=accepted
    else
        status=runtime_or_digest_failed
    fi
    printf '%s,%s\n' "$name" "$status" >> run/out/opt/acceptance.csv
done
(( ${#variants[@]} > 2 ))
stage warm_sweep
run/sweep 23 1 0 "${variants[@]}" > run/out/opt/sweep.csv 2> run/out/opt/sweep.log
mapfile -t finalists < <(tail -n +2 run/out/opt/sweep.csv | sort -t, -k9,9nr | cut -d, -f1 | grep -v '^early4_control$' | head -n 4)
final=(early4_control "$control")
for name in "${finalists[@]}"; do final+=("$name" "$root/run/opt/$name/libregion_snn.so"); done
stage finalists
for seed in 1 2 17; do
    run/sweep 31 "$seed" 0 "${final[@]}" > "run/out/opt/final_seed${seed}.csv" 2> "run/out/opt/final_seed${seed}.log"
done
for name in "${finalists[@]}"; do
    LD_LIBRARY_PATH="$root/run/opt/$name:$LD_LIBRARY_PATH" run/w11/region_snn --relay --poll 1 --exchange-controls --ticks 30000 --samples 13 --seed 2 > "run/out/opt/${name}_exchange.csv"
done
nvidia-smi -q -d PERFORMANCE,CLOCK,POWER > run/out/opt/gpu_after.txt
sha256sum "$control" run/opt/*/libregion_snn.so > run/out/opt/build.SHA256
cp sweep/SOURCE.SHA256 run/out/opt/
stage done
