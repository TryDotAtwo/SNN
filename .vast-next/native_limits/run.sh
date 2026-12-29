#!/usr/bin/env bash
set -euo pipefail
cd /root/snn
root=$PWD
out="$root/run/out/native_limits"
mkdir -p "$out"
exec > >(tee "$out/progress.log") 2>&1
export PATH="/usr/local/cuda/bin:${HOME}/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="$root/run/ring:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
stage build_native_limits
sha256sum --quiet -c native_limits/SOURCE.SHA256
nvcc -std=c++17 -arch=sm_86 native_limits/device.cu -o run/device_limits
run/device_limits > "$out/device.csv"
flags=(-O3 -std=c++17 -lineinfo -arch=sm_86 -Xcompiler=-fPIC -Xptxas=-v -DHYBRID_REGION_COMPUTE_WARPS=11 -I"$root")
names=()
jobs=()
build() {
    local name=$1 source=$2
    shift 2
    local dir="$root/run/opt/$name"
    mkdir -p "$dir"
    if nvcc "${flags[@]}" "$@" -c "$source" -o "$dir/relay.o" > "$out/$name.ptxas.log" 2>&1; then
        nvcc -arch=sm_86 -shared "$root/run/w11/direct.o" "$dir/relay.o" -o "$dir/libregion_snn.so"
    fi
}
for cap in 152 160 164 166 170 176; do
    name="native_reg$cap"
    names+=("$name")
    build "$name" native_limits/region_relay.cu --maxrregcount="$cap" &
    jobs+=($!)
done
names+=(native_launch_bounds)
build native_launch_bounds native_limits/region_relay.cu -DHYBRID_REGION_NATIVE_BOUNDS=1 &
jobs+=($!)
for job in "${jobs[@]}"; do wait "$job"; done
stage await_selected
while ! test -s selected.status; do sleep 5; done
stage verify_native_limits
control="$root/run/w11/libregion_snn.so"
prior="$root/run/opt/final_w40_u6_e2/libregion_snn.so"
assembled="$root/run/selected/libregion_snn.so"
if test -f "$assembled" && test "$(cat selected.status)" = 0; then prior="$assembled"; fi
variants=(cap168 "$prior" w44_u6 "$root/run/opt/final_w44_u6_e2/libregion_snn.so")
printf 'variant,registers,status\n' > "$out/acceptance.csv"
for name in "${names[@]}"; do
    lib="$root/run/opt/$name/libregion_snn.so"
    regs=$(sed -nE 's/.*Used ([0-9]+) registers.*/\1/p' "$out/$name.ptxas.log" | sed -n '1p')
    if ! test -f "$lib"; then status=compile_failed
    elif grep -Eq '[1-9][0-9]* bytes (stack frame|spill stores|spill loads)' "$out/$name.ptxas.log"; then status=spill
    elif run/sweep 1 1 1 early4_control "$control" "$name" "$lib" > /dev/null 2> "$out/$name.check.log"; then
        variants+=("$name" "$lib")
        status=accepted
    else status=launch_or_digest_failed
    fi
    printf '%s,%s,%s\n' "$name" "$regs" "$status" >> "$out/acceptance.csv"
done
for seed in 1 2 17; do
    run/sweep 31 "$seed" 0 "${variants[@]}" > "$out/seed$seed.csv" 2> "$out/seed$seed.log"
done
cp native_limits/SOURCE.SHA256 "$out/"
find run/opt -path '*/native_*/libregion_snn.so' -print0 | sort -z | xargs -0 -r sha256sum > "$out/build.SHA256"
stage done
