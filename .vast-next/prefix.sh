set -eu
cd /root
trap 'echo $? >prefix.exit' EXIT
tar xf prefix.tgz
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH SHD_CUDA_ARCH=sm_89 SHD_CUBE_COUNTS=1 SHD_CUBE_FAST_INFER=1 SHD_INFERENCE_SCHEDULE=compact SHD_ROUTE_SCALE=64 CUBE_UNROLL=1 CUBE_EARLY=3
rustc --edition 2021 training/shd/instrument_native.rs -o instrument_prefix
for t in 15 20; do
    arm=p$t
    mkdir -p "$arm"
    cp cube-front/{libcube_big.so,run,full_inference.o,native_plan.o,native_relay.o} "$arm/"
    ./instrument_prefix .vast-next/inside_fold_schedule/region_snn_device.cuh "$arm/region_training_device.cuh"
    export CUBE_PREFIX=$t
    bash training/shd/build_full.sh "$arm" cube-forward >"$arm/build.log" 2>&1 &
    jobs+=("$!")
    bash training/shd/build_full.sh "$arm" support >"$arm/support.log" 2>&1 &
    jobs+=("$!")
done
for job in "${jobs[@]}"; do wait "$job"; done
for t in 15 20; do
  arm=p$t
  CUBE_PREFIX=$t SHD_INFERENCE_LINK_BASE="/root/$arm" bash training/shd/build_full.sh "$arm" beam-link >"$arm/link.log" 2>&1
  CUBE_QUEUE=1 "$arm/run" pure-frontier fine "$arm"
  nvidia-smi --query-gpu=clocks.sm,power.draw --format=csv
done
