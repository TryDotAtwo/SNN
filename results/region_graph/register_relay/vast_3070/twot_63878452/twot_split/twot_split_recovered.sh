#!/usr/bin/env bash
set -euo pipefail
cd /root/snn
root=$PWD
out="$root/run/out/twot_split"
mkdir -p "$out"
exec > >(tee "$out/progress.log") 2>&1
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH="$root/run/ring:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
cp twot_split/run.sh twot_split_recovered.sh "$out/"
host="$root/run/twot/split_direct.o"
baseline="$root/run/opt/sustain_fix1_4wait64/libregion_snn.so"
variants=(baseline "$baseline" twot_sched_a "$root/run/opt/twot_sched_a/libregion_snn.so")
for idle in 0 64 128; do
    dir="$root/run/opt/twot_split_$idle"
    if test -s "$dir/relay.o"; then
        nvcc -arch=sm_86 -shared "$host" "$dir/relay.o" -o "$dir/libregion_snn.so"
        sha256sum "$dir/libregion_snn.so" >> "$out/build.SHA256"
    fi
done
while ! test -s twot_regtail_test.status; do sleep 3; done
echo checking
for idle in 0 64 128; do
    dir="$root/run/opt/twot_split_$idle"
    if test -s "$dir/libregion_snn.so" && SNN_BENCH_TICKS=1024 run/twot_sweep 1 1 1 baseline "$baseline" "twot_split_$idle" "$dir/libregion_snn.so" > /dev/null 2> "$out/split$idle.check.log"; then
        variants+=("twot_split_$idle" "$dir/libregion_snn.so")
    fi
done
echo timing
for seed in 1 2 37; do
    SNN_BENCH_TICKS=300000 run/twot_sweep 17 "$seed" 0 "${variants[@]}" > "$out/seed$seed.csv" 2> "$out/seed$seed.log"
done
echo done

