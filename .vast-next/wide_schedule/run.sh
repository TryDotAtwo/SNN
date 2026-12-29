#!/usr/bin/env bash
set -euo pipefail
cd /root/snn
root=$PWD
out="$root/run/out/wide_schedule"
mkdir -p "$out" run/wide
exec > >(tee "$out/progress.log") 2>&1
export PATH="/usr/local/cuda/bin:${HOME}/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="$root/run/ring:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
stage verify_sources
sha256sum --quiet -c wide_schedule/SOURCE.SHA256
flags=(-O3 -std=c++17 -lineinfo -arch=sm_86 -Xcompiler=-fPIC -Xptxas=-v -DHYBRID_REGION_RESIDENT_CTAS=46 -DHYBRID_REGION_COMPUTE_WARPS=12 -I"$root")
while ! test -s wide_stock.status; do sleep 3; done
direct=
names=()
jobs=()
batch=()
linked=0
join_direct() {
    if (( linked == 0 )); then linked=1; fi
}
link_batch() {
    for i in "${!jobs[@]}"; do
        if wait "${jobs[i]}"; then
            join_direct
            local name="${batch[i]}"
            nvcc -arch=sm_86 -shared run/wide/w12_direct.o "run/opt/$name/relay.o" -o "run/opt/$name/libregion_snn.so"
        fi
    done
    jobs=()
    batch=()
}
compile() {
    local name=$1 cap=$2 tensor=$3 edge=$4 bias=$5 unroll=$6 early=$7 forward=$8
    shift 8
    local dir="$root/run/opt/$name"
    mkdir -p "$dir"
    nvcc "${flags[@]}" --maxrregcount="$cap" -DHYBRID_REGION_SHARED_TENSOR_WORDS="$tensor" -DHYBRID_REGION_SHARED_EDGE_WORDS="$edge" -DHYBRID_REGION_SHARED_TENSOR_BIAS="$bias" -DHYBRID_REGION_TICK_UNROLL="$unroll" -DHYBRID_REGION_MMA_BEFORE_RECEIVE="$early" -DHYBRID_REGION_RELAY_FORWARD_OUTPUT="$forward" "$@" -c wide_schedule/region_relay.cu -o "$dir/relay.o" > "$out/$name.ptxas.log" 2>&1
}
queue() {
    names+=("$1")
    batch+=("$1")
    compile "$@" &
    jobs+=($!)
    if (( ${#jobs[@]} == 6 )); then link_batch; fi
}
stage compile_schedule
for early in 0 1 3 4; do
  queue "w12_sched_u4_m$early" 128 4 14 0 4 "$early" 1 -DHYBRID_REGION_MAILBOX_STRIDE_WORDS=1
done
for u in 3 5 6 7 8 10; do
  queue "w12_sched_u${u}_m2" 128 4 14 0 "$u" 2 1 -DHYBRID_REGION_MAILBOX_STRIDE_WORDS=1
done
for u in 4 6; do
  queue "w12_sched_u${u}_e12" 128 4 12 0 "$u" 2 1 -DHYBRID_REGION_MAILBOX_STRIDE_WORDS=1
  queue "w12_sched_u${u}_o2" 128 4 14 0 "$u" 2 1 -DHYBRID_REGION_MAILBOX_STRIDE_WORDS=1 -Xptxas=-O2
done
link_batch
stage await_opt
while ! test -s wide_opt.status; do sleep 5; done
stage verify_w12
baseline="$root/run/desktop/libregion_snn.so"
variants=(w11_recheck "$baseline")
numeric=w12_stock_legacy
printf 'variant,registers,stack_bytes,spill_store_bytes,spill_load_bytes,status\n' > "$out/acceptance.csv"
for name in "${names[@]}"; do
    lib="$root/run/opt/$name/libregion_snn.so"
    comp="$out/$name.ptxas.log"
    regs=$(sed -nE 's/.*Used ([0-9]+) registers.*/\1/p' "$comp" | sed -n '1p')
    spill=$(sed -nE 's/.* ([0-9]+) bytes stack frame, ([0-9]+) bytes spill stores, ([0-9]+) bytes spill loads.*/\1,\2,\3/p' "$comp" | sed -n '1p')
    if ! test -f "$lib"; then
        status=compile_failed
    else
        ref="${numeric:-$name}"
        if run/w46_sweep 1 1 1 "$ref" "$root/run/opt/$ref/libregion_snn.so" "$name" "$lib" > /dev/null 2> "$out/$name.check.log"; then
            variants+=("$name" "$lib")
            numeric=$ref
            status=accepted
        else status=launch_route_or_digest_failed
        fi
    fi
    printf '%s,%s,%s,%s\n' "$name" "$regs" "${spill:-,,}" "$status" >> "$out/acceptance.csv"
done
stage w12_timing
if (( ${#variants[@]} > 2 )); then
    run/w46_sweep 19 1 0 "${variants[@]}" > "$out/screen.csv" 2> "$out/screen.log"
    mapfile -t best < <(tail -n +2 "$out/screen.csv" | sort -t, -k9,9nr | cut -d, -f1 | grep '^w12_sched_' | sed -n '1,3p')
    variants=(w11_recheck "$baseline" w12_stock_t4_u4 "$root/run/opt/w12_stock_t4_u4/libregion_snn.so")
    for name in "${best[@]}"; do variants+=("$name" "$root/run/opt/$name/libregion_snn.so"); done
    for seed in 1 2 17; do
        run/w46_sweep 31 "$seed" 0 "${variants[@]}" > "$out/seed$seed.csv" 2> "$out/seed$seed.log"
    done
fi
cp wide_schedule/SOURCE.SHA256 "$out/"
find run/opt -path '*/w12_sched_*/libregion_snn.so' -print0 | sort -z | xargs -0 -r sha256sum > "$out/build.SHA256"
stage done
