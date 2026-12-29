set -eu
cd /root
trap 'echo $? >sched.exit' EXIT
cp build_full.sh training/shd/
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH SHD_CUDA_ARCH=sm_89 SHD_CUBE_COUNTS=1 SHD_CUBE_FAST_INFER=1 SHD_INFERENCE_SCHEDULE=compact SHD_ROUTE_SCALE=64
bash training/shd/build_full.sh cube-front support >support.log 2>&1 &
support=$!
for arm in u1 delay; do
    mkdir -p "$arm"
    cp cube-front/{libcube_big.so,run,region_training_device.cuh,full_inference.o,native_plan.o,native_relay.o} "$arm/"
    export CUBE_UNROLL=1 CUBE_EARLY=3
    if [[ "$arm" == delay ]]; then export CUBE_EARLY=0; fi
    bash training/shd/build_full.sh "$arm" cube-forward >"$arm/build.log" 2>&1 &
    jobs+=("$!")
done
wait "$support"
for job in "${jobs[@]}"; do wait "$job"; done
for arm in u1 delay; do
  SHD_INFERENCE_LINK_BASE=/root/cube-front bash training/shd/build_full.sh "$arm" beam-link >"$arm/link.log" 2>&1
  grep -A2 "Function properties for .*region_snn_training.*Lb1ELb1ELb1ELb1ELb1ELb0E" "$arm/build.log"
  CUBE_QUEUE=1 "$arm/run" pure-frontier fine "$arm"
  nvidia-smi --query-gpu=clocks.sm,power.draw --format=csv
done
