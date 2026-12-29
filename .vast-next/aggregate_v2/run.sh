#!/usr/bin/env bash
set -euo pipefail
cd /root/snn
root=$PWD
out="$root/run/out/aggregate_v2"
mkdir -p "$out"
exec > >(tee "$out/progress.log") 2>&1
export PATH="/usr/local/cuda/bin:${HOME}/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="$root/run/ring:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
stage build_aggregate
sha256sum --quiet -c aggregate_v2/SOURCE.SHA256
g++ -O3 -std=c++17 aggregate_v2/sweep.cpp -ldl -o run/aggregate2_sweep
flags=(-O3 -std=c++17 -lineinfo -arch=sm_86 -Xcompiler=-fPIC -Xptxas=-v -DHYBRID_REGION_COMPUTE_WARPS=11 -DHYBRID_REGION_AGGREGATE_REMOTE=1 --maxrregcount=168 -I"$root")
mkdir -p run/opt/aggregate
nvcc "${flags[@]}" -c aggregate_v2/region_snn.cu -o run/opt/aggregate_v2/direct.o > "$out/direct.ptxas.log" 2>&1 &
direct=$!
names=()
pids=()
compile_relay() {
    local name=$1 early=$2 unroll=$3 bias=$4
    local dir="$root/run/opt/$name"
    mkdir -p "$dir"
    nvcc "${flags[@]}" -DHYBRID_REGION_MMA_BEFORE_RECEIVE="$early" -DHYBRID_REGION_TICK_UNROLL="$unroll" -DHYBRID_REGION_SHARED_TENSOR_BIAS="$bias" -c aggregate_v2/region_relay.cu -o "$dir/relay.o" > "$out/$name.ptxas.log" 2>&1
}
for conf in 2:1:0 2:2:0 2:4:0 4:4:0 2:1:1 2:2:1 2:4:1 4:4:1; do
    IFS=: read -r early unroll bias <<< "$conf"
    name="agg2_e${early}_u${unroll}_b$bias"
    names+=("$name")
    compile_relay "$name" "$early" "$unroll" "$bias" &
    pids+=($!)
done
wait "$direct"
for i in "${!pids[@]}"; do
    if wait "${pids[i]}"; then
        name="${names[i]}"
        nvcc -arch=sm_86 -shared run/opt/aggregate_v2/direct.o "run/opt/$name/relay.o" -o "run/opt/$name/libregion_snn.so"
    fi
done
stage await_final_tuning
while ! test -s final_tuning.status; do sleep 5; done
stage verify_aggregate
control="$root/run/w11/libregion_snn.so"
prior="$root/run/opt/refine_u4_e2/libregion_snn.so"
variants=(early4_control "$control" refine_u4_e2 "$prior")
printf 'variant,status\n' > "$out/acceptance.csv"
for name in "${names[@]}"; do
    lib="$root/run/opt/$name/libregion_snn.so"
    if ! test -f "$lib"; then status=compile_failed
    elif grep -Eq '[1-9][0-9]* bytes (stack frame|spill stores|spill loads)' "$out/$name.ptxas.log"; then status=spill
    elif run/aggregate2_sweep 1 1 1 early4_control "$control" "$name" "$lib" > /dev/null 2> "$out/$name.check.log"; then
        variants+=("$name" "$lib")
        status=accepted
    else status=runtime_or_digest_failed
    fi
    printf '%s,%s\n' "$name" "$status" >> "$out/acceptance.csv"
done
stage measure_aggregate
if (( ${#variants[@]} > 4 )); then
    run/aggregate2_sweep 23 1 0 "${variants[@]}" > "$out/screen.csv" 2> "$out/screen.log"
    mapfile -t best < <(tail -n +2 "$out/screen.csv" | sort -t, -k9,9nr | cut -d, -f1 | grep -E '^agg2_' | sed -n '1,3p')
    variants=(early4_control "$control" refine_u4_e2 "$prior")
    for name in "${best[@]}"; do variants+=("$name" "$root/run/opt/$name/libregion_snn.so"); done
    for seed in 1 2 17; do
        run/aggregate2_sweep 31 "$seed" 0 "${variants[@]}" > "$out/seed$seed.csv" 2> "$out/seed$seed.log"
    done
    LD_LIBRARY_PATH="$(dirname "$prior"):$LD_LIBRARY_PATH" run/w11/region_snn --relay --poll 1 --exchange-controls --ticks 30000 --samples 13 --seed 2 > "$out/refine_u4_e2_exchange.csv"
    for name in "${best[@]}"; do
        LD_LIBRARY_PATH="$root/run/opt/$name:$LD_LIBRARY_PATH" run/w11/region_snn --relay --poll 1 --exchange-controls --ticks 30000 --samples 13 --seed 2 > "$out/$name.exchange.csv"
    done
fi
cp aggregate_v2/SOURCE.SHA256 "$out/"
find run/opt -path '*/agg2_*/libregion_snn.so' -print0 | sort -z | xargs -0 -r sha256sum > "$out/build.SHA256"
stage done
