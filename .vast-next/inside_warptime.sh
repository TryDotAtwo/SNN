#!/usr/bin/env bash
set -euo pipefail
cd /root/snn
root=$PWD
out="$root/run/out/inside_warptime"
mkdir -p "$out"
exec > >(tee "$out/progress.log") 2>&1
export PATH="/usr/local/cuda/bin:${HOME}/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="$root/run/ring:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
sha256sum --quiet -c inside_warptime.SHA256
cp "$0" inside_warptime.SHA256 "$out/"
flags=(-O3 -std=c++17 -lineinfo -arch=sm_86 -Xcompiler=-fPIC -Xptxas=-v --maxrregcount=128
       -DHYBRID_REGION_RESIDENT_CTAS=46 -DHYBRID_REGION_COMPUTE_WARPS=12 -DHYBRID_REGION_CAPACITY_GROUPS=12
       -DHYBRID_REGION_MAILBOX_STRIDE_WORDS=1 -DHYBRID_REGION_SCHEDULER_LAYOUT=1
       -DHYBRID_REGION_SHARED_TENSOR_WORDS=4 -DHYBRID_REGION_SHARED_EDGE_WORDS=12
       -DHYBRID_REGION_SHARED_TENSOR_BIAS=0 -DHYBRID_REGION_RELAY_FORWARD_OUTPUT=1
       -DHYBRID_REGION_RELAY_FINISH_PERIOD=4 -DHYBRID_REGION_FUSE_CUDA_PAIRS=1
       -DHYBRID_REGION_PACK_CURRENT=2 -DHYBRID_REGION_TICK_UNROLL=5 -DHYBRID_REGION_MMA_BEFORE_RECEIVE=3
       -DHYBRID_REGION_CUDA_WEIGHT_VECTOR=1 -DHYBRID_REGION_RELAY_IDLE_NS=64 -I"$root")
direct="$out/direct.o"
nvcc "${flags[@]}" -c inside_warptime/region_snn.cu -o "$direct" > "$out/direct.ptxas.log" 2>&1 &
pids=($!)
for spec in "c0t0 0 0" "c0t1 0 1" "c2t1 2 1"; do
    read -r name cuda tensor <<< "$spec"
    dir="$root/run/opt/inside_warptime_$name"
    mkdir -p "$dir"
    nvcc "${flags[@]}" -DHYBRID_REGION_TENSOR_REGISTER_TILES="$tensor" -DHYBRID_REGION_CUDA_COEFF_SHARED_PAIRS="$cuda" \
        -c inside_warptime/region_relay.cu -o "$dir/relay.o" > "$out/$name.ptxas.log" 2>&1 &
    pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
for name in c0t0 c0t1 c2t1; do
    dir="$root/run/opt/inside_warptime_$name"
    nvcc -arch=sm_86 -shared "$direct" "$dir/relay.o" -o "$dir/libregion_snn.so"
    sha256sum "$dir/libregion_snn.so" >> "$out/build.SHA256"
done
while ! test -s inside_shape.status; do sleep 2; done
launcher="$root/run/opt/twot_mat_pack2_sched/region_snn"
for seed in 1 37 97; do
    for name in c0t0 c0t1 c2t1; do
        env SNN_WARP_CLOCK_CSV="$out/$name.clocks.csv" LD_LIBRARY_PATH="$root/run/opt/inside_warptime_$name:$LD_LIBRARY_PATH" "$launcher" \
            --relay --poll 0 --ticks 300000 --samples 7 --seed "$seed" \
            > "$out/$name.seed$seed.csv" 2> "$out/$name.seed$seed.log"
    done
done

