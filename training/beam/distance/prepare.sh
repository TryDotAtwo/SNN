#!/usr/bin/env bash
set -euo pipefail
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export SHD_CUDA_ARCH=sm_86 SHD_CUBE_PATH=1 CUBE_COPIES=1 CUBE_QUEUE=1 CUBE_UNROLL=1 CUBE_EARLY=0
export CUBE_PATH_MODE=integral CUBE_EVENT_TICKS=25 CUBE_LOCAL_MODE=0 CUBE_ROUTE=off CUBE_LOCAL_SKIP=0

job=${1:?s3r,s4r,t3r,t4r}
[[ "$job" =~ ^[st][34]r$ && -f .cube-experiment-copy && ! -e setup.exit ]]
trap 'echo $? > setup.exit' EXIT
mkdir -p out
cp base/hard*.csv base/panel*.bin out/
(nvidia-smi --query-gpu=name,uuid,driver_version,compute_cap,memory.total,power.limit --format=csv; nvcc --version;rustc --version;lscpu|grep "Model name") >out/host.txt

rustc --edition=2021 training/beam/scale/stage.rs -o stage
./stage "${job:1:1}"
if [[ "$job" == s* ]];then
  SHD_CUBE_FAST_BACKWARD=1 SHD_CUBE_EVENT_TRAIN=1 bash training/beam/build_cube_batch.sh train >train.log 2>&1
else
  sed -n '1,/^fi$/p' training/beam/scale/wide.sh | sed 's/sm_89/sm_86/g' | bash
  sed -i 's/1\.\.=256/1..=16384/g' wide/training/beam/cube_pilot.rs
  sed -n '1,/^fi$/p' training/beam/scale/long.sh | bash
  CUBE_GRAPH=1 CUBE_WIDTH=1280 wide/cube-front/long pure-frontier base/trans trans_e24_w1280 >old.log 2>&1
fi
date -u
