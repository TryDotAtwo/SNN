#!/usr/bin/env bash
set -euo pipefail
cd /root/snn
root=$PWD
out="$root/run/out/desktop46"
mkdir -p "$out"
exec > >(tee "$out/progress.log") 2>&1
export PATH="/usr/local/cuda/bin:${HOME}/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="$root/run/ring:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
stage build_desktop46
sha256sum --quiet -c desktop46/SOURCE.SHA256
flags=(-O3 -std=c++17 -lineinfo -arch=sm_86 -Xcompiler=-fPIC -Xptxas=-v -DHYBRID_REGION_RESIDENT_CTAS=46 -I"$root")
launch() {
    local p=$1 r=$2
    mkdir -p "run/desktop46/$p"
    nvcc "${flags[@]}" --maxrregcount="$r" -DHYBRID_REGION_COMPUTE_WARPS="$p" -c desktop46/region_snn.cu -o "run/desktop46/$p/direct.o" > "$out/w$p.direct.ptxas.log" 2>&1
    g++ -O3 -std=c++17 -I"$root" -DHYBRID_REGION_RESIDENT_CTAS=46 -DHYBRID_REGION_COMPUTE_WARPS="$p" desktop46/full_lift.cpp -o "run/desktop46/$p/metrics"
    "run/desktop46/$p/metrics" > "$out/w$p.metrics.csv"
    awk -F, 'NR==2 {pass=($11>=.255 && $11<.265 && $12>=.465 && $12<.475 && $13>=3.065 && $13<3.075)} END {exit !pass}' "$out/w$p.metrics.csv"
}
launch 10 184 & preflight10=$!
launch 11 168 & preflight11=$!
names=()
jobs=()
batch=()
linked=0
finish_direct() {
    if (( linked == 0 )); then wait "$preflight10"; wait "$preflight11"; linked=1; fi
}
link_batch() {
    for i in "${!jobs[@]}"; do
        if wait "${jobs[i]}"; then
            finish_direct
            local name="${batch[i]}" p drive
            drive="${name#desktop}"
            p="${drive%%_*}"
            nvcc -arch=sm_86 -shared "run/desktop46/$p/direct.o" "run/opt/$name/relay.o" -o "run/opt/$name/libregion_snn.so"
        fi
    done
    jobs=()
    batch=()
}
build() {
    local name=$1 p=$2 unroll=$3 early=$4 cap=$5 bias=$6
    local dir="$root/run/opt/$name"
    mkdir -p "$dir"
    nvcc "${flags[@]}" -DHYBRID_REGION_COMPUTE_WARPS="$p" --maxrregcount="$cap" -DHYBRID_REGION_MMA_BEFORE_RECEIVE="$early" -DHYBRID_REGION_TICK_UNROLL="$unroll" -DHYBRID_REGION_SHARED_TENSOR_BIAS="$bias" -c desktop46/region_relay.cu -o "$dir/relay.o" > "$out/$name.ptxas.log" 2>&1
}
queue() {
    names+=("$1")
    batch+=("$1")
    build "$@" &
    jobs+=($!)
    if (( ${#jobs[@]} == 6 )); then link_batch; fi
}
for p in 10 11; do
    cap=168
    if (( p == 10 )); then cap=184; fi
    for u in 1 2 4 6 8; do queue "desktop${p}_u${u}_e2_r${cap}_b1" "$p" "$u" 2 "$cap" 1; done
    for u in 4 6; do queue "desktop${p}_u${u}_e4_r${cap}_b1" "$p" "$u" 4 "$cap" 1; done
done
for cap in 168 176; do queue "desktop10_u6_e2_r${cap}_b1" 10 6 2 "$cap" 1; done
for u in 2 4 6; do queue "desktop10_u${u}_e2_r184_b0" 10 "$u" 2 184 0; done
link_batch
finish_direct
stage await_same_graph
while ! test -s w46_same.status; do sleep 5; done
stage verify_desktop46
prior="$root/run/selected/libregion_snn.so"
variants=(w40_u6 "$prior")
if test -s run/out/w46_same/seed1.csv; then
    same=$(awk -F, 'FNR>1 && $1 ~ /^same46/ { total[$1]+=$9 } END {for (name in total) print name, total[name]}' run/out/w46_same/seed{1,2,17}.csv | sort -k2,2nr | sed -n '1p' | cut -d' ' -f1)
    if [[ -n "$same" ]]; then variants+=("$same" "$root/run/opt/$same/libregion_snn.so"); fi
fi
controls=("${variants[@]}")
declare -A numeric=()
printf 'variant,status\n' > "$out/acceptance.csv"
for name in "${names[@]}"; do
    lib="$root/run/opt/$name/libregion_snn.so"
    drive="${name#desktop}"
    p="${drive%%_*}"
    ref="${numeric[$p]:-$name}"
    if ! test -f "$lib"; then status=compile_failed
    elif ! awk '/Compiling entry function/ { production=index($0,"kernelILb0ELb1EE")>0 } production && /[1-9][0-9]* bytes (stack frame|spill stores|spill loads)/ { bad=1 } END { exit bad }' "$out/$name.ptxas.log"; then status=hot_path_spill
    elif run/w46_sweep 1 1 1 "$ref" "$root/run/opt/$ref/libregion_snn.so" "$name" "$lib" > /dev/null 2> "$out/$name.check.log"; then
        variants+=("$name" "$lib")
        numeric[$p]="$ref"
        status=accepted
    else status=runtime_or_digest_failed
    fi
    printf '%s,%s\n' "$name" "$status" >> "$out/acceptance.csv"
done
stage measure_desktop46
if (( ${#variants[@]} > ${#controls[@]} )); then
    run/w46_sweep 23 1 0 "${variants[@]}" > "$out/screen.csv" 2> "$out/screen.log"
    mapfile -t best < <(tail -n +2 "$out/screen.csv" | sort -t, -k9,9nr | cut -d, -f1 | grep -E '^desktop' | sed -n '1,4p')
    variants=("${controls[@]}")
    for name in "${best[@]}"; do variants+=("$name" "$root/run/opt/$name/libregion_snn.so"); done
    for p in 10 11; do
        if ! printf '%s\n' "${best[@]}" | grep -q "^desktop${p}_"; then
            other=$(sort -t, -k9,9nr "$out/screen.csv" | cut -d, -f1 | grep "^desktop${p}_" | sed -n '1p')
            if [[ -n "$other" ]]; then variants+=("$other" "$root/run/opt/$other/libregion_snn.so"); fi
        fi
    done
    for seed in 1 2 17; do
        run/w46_sweep 31 "$seed" 0 "${variants[@]}" > "$out/seed$seed.csv" 2> "$out/seed$seed.log"
    done
fi
cp desktop46/SOURCE.SHA256 "$out/"
find run/opt -path '*/desktop*/libregion_snn.so' -print0 | sort -z | xargs -0 -r sha256sum > "$out/build.SHA256"
stage done
