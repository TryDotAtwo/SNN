#!/usr/bin/env bash
# Run in an independent, disposable checkout on each host.
set -euo pipefail
arm=${1:?joint or trans}
side=${2:?3 or 4}
[[ $arm == joint || $arm == trans ]]
[[ $side == 3 || $side == 4 ]]
[[ -f .cube-experiment-copy && ! -e staged ]]
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export SHD_CUDA_ARCH=sm_89 SHD_CUBE_PATH=1 CUBE_COPIES=2 CUBE_QUEUE=1 CUBE_UNROLL=1 CUBE_EARLY=0
export CUBE_PATH_MODE=integral CUBE_EVENT_TICKS=25 CUBE_LOCAL_MODE=0 CUBE_ROUTE=off CUBE_LOCAL_SKIP=0
mkdir -p out/"$arm"
rustc --edition=2021 training/beam/scale/stage.rs -o stage
./stage "$side"
touch staged
(nvidia-smi --query-gpu=name,uuid,driver_version,compute_cap,memory.total,power.limit --format=csv; nvcc --version;rustc --version;lscpu|grep "Model name") >out/host.txt
if [[ $arm == trans ]];then
    cp out/host.txt out/trans-host.txt
    SHD_CUBE_PACKED_CARRY=1 SHD_CUBE_FAST_INFER=1 SHD_CUBE_EVENT_CELLS=1 bash training/beam/build_cube_batch.sh front >front.log 2>&1
    CUBE_PATH_ORDER=1 cube-front/run pure-big-fit out/trans >out/trans/fit.log 2>&1
    tar czf trans.tgz out/trans-host.txt out/trans
else
    export SHD_CUBE_FAST_BACKWARD=1 SHD_CUBE_EVENT_TRAIN=1
    bash training/beam/build_cube_batch.sh train >train.log 2>&1
    export CUBE_MMA_GRAD=1 CUBE_CREDIT=full CUBE_CORE_SAMPLES=32
    export CUBE_SEGMENTS=mixed CUBE_TURN=1 CUBE_EVENT_JOINT=1 CUBE_AUX_WEIGHT=0
    export CUBE_NEXT_WEIGHT=1 CUBE_EPOCHS=24 CUBE_EVENT_OUTPUT=out/joint/weights.bin
    cube-train/run pure-path-fit out/joint >out/joint/fit.log 2>&1
fi
