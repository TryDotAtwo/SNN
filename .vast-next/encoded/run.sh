#!/usr/bin/env bash
set -euo pipefail
cd /root/snn
root=$PWD
out="$root/run/out/encoded"
mkdir -p "$out"
exec > >(tee "$out/progress.log") 2>&1
export PATH="/usr/local/cuda/bin:${HOME}/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="$root/run/ring:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
stage build_encoded
sha256sum --quiet -c encoded/SOURCE.SHA256
rustc --test -O encoded/verify.rs -o run/encoded_verify
run/encoded_verify > "$out/bit_oracle.log"
flags=(-O3 -std=c++17 -lineinfo -arch=sm_86 -Xcompiler=-fPIC -Xptxas=-v -DHYBRID_REGION_COMPUTE_WARPS=11 -I"$root")
names=()
jobs=()
compile() {
    local name=$1 mode=$2 bias=$3 early=$4 cap=$5
    local dir="$root/run/opt/$name"
    mkdir -p "$dir"
    if nvcc "${flags[@]}" --maxrregcount="$cap" -DHYBRID_REGION_ENCODE_TENSOR_SPIKES="$mode" -DHYBRID_REGION_SHARED_TENSOR_BIAS="$bias" -DHYBRID_REGION_MMA_BEFORE_RECEIVE="$early" -c encoded/region_relay.cu -o "$dir/relay.o" > "$out/$name.ptxas.log" 2>&1; then
        nvcc -arch=sm_86 -shared "$root/run/w11/direct.o" "$dir/relay.o" -o "$dir/libregion_snn.so"
    fi
}
queue() {
    names+=("$1")
    compile "$@" &
    jobs+=($!)
    if (( ${#jobs[@]} == 6 )); then
        for job in "${jobs[@]}"; do wait "$job"; done
        jobs=()
    fi
}
for mode in 1 2; do
    for bias in 0 1; do
        for early in 0 2 4; do
            queue "enc${mode}_b${bias}_e$early" "$mode" "$bias" "$early" 168
        done
    done
done
for early in 0 4; do
    queue "enc1_b0_e${early}_r160" 1 0 "$early" 160
done
for job in "${jobs[@]}"; do wait "$job"; done
stage await_layout
while ! test -s layout.status; do sleep 5; done
stage verify_encoded
control="$root/run/w11/libregion_snn.so"
variants=(early4_control "$control")
printf 'variant,status\n' > "$out/acceptance.csv"
for name in "${names[@]}"; do
    lib="$root/run/opt/$name/libregion_snn.so"
    if ! test -f "$lib"; then status=compile_failed
    elif grep -Eq '[1-9][0-9]* bytes (stack frame|spill stores|spill loads)' "$out/$name.ptxas.log"; then status=spill
    elif run/sweep 1 1 1 early4_control "$control" "$name" "$lib" > /dev/null 2> "$out/$name.check.log"; then
        variants+=("$name" "$lib")
        status=accepted
    else status=runtime_or_digest_failed
    fi
    printf '%s,%s\n' "$name" "$status" >> "$out/acceptance.csv"
done
stage encoded_speed
if (( ${#variants[@]} > 2 )); then
    run/sweep 23 1 0 "${variants[@]}" > "$out/screen.csv" 2> "$out/screen.log"
    mapfile -t best < <(tail -n +2 "$out/screen.csv" | sort -t, -k9,9nr | cut -d, -f1 | grep -v '^early4_control$' | sed -n '1,3p')
    variants=(early4_control "$control")
    for name in "${best[@]}"; do variants+=("$name" "$root/run/opt/$name/libregion_snn.so"); done
    for seed in 1 2 17; do
        run/sweep 31 "$seed" 0 "${variants[@]}" > "$out/seed$seed.csv" 2> "$out/seed$seed.log"
    done
fi
cp encoded/SOURCE.SHA256 "$out/"
find run/opt -path '*/enc*/libregion_snn.so' -print0 | sort -z | xargs -0 -r sha256sum > "$out/build.SHA256"
stage done
