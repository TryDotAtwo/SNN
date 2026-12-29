#!/usr/bin/env bash
# Run in a fresh disposable copy containing the original beam & SHD sources,
# out/hard{18,36}.csv, out/panel-*.bin, and the epoch-80 weights in joint/.
set -euo pipefail
side=${1:?3 or 4}
[[ -e .cube-experiment-copy && ( "$side" == 3 || "$side" == 4 ) ]]
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export SHD_CUDA_ARCH=sm_86 SHD_CUBE_PATH=1 CUBE_COPIES=1 CUBE_QUEUE=1 CUBE_UNROLL=1 CUBE_EARLY=0
export SHD_CUBE_PACKED_CARRY=1 SHD_CUBE_FAST_INFER=1 SHD_CUBE_EVENT_CELLS=1
export CUBE_PATH_MODE=integral CUBE_EVENT_TICKS=25 CUBE_LOCAL_MODE=0 CUBE_ROUTE=off CUBE_LOCAL_SKIP=0
export CUBE_GRAPH=0 CUBE_TURN=1 CUBE_EVENT_RESET=0 CUBE_WIDTH=${CUBE_WIDTH:-1280}
export CUBE_SPIKE_WEIGHTS="$PWD/joint/weights.bin"
m=18; if [[ $side == 4 ]];then m=36;fi
[[ -s out/hard$m.csv && -s out/panel-$m-1.bin && -s joint/final.f32le && -s joint/final.io && -s joint/weights.bin ]]
tag=joint_test_e80_w$CUBE_WIDTH
[[ ! -s joint/${tag}_summary.csv ]]
date -u
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total,memory.free,power.limit --format=csv | tee host.txt
if [[ ! -f built ]];then
    for generator in scale/stage scale/wide scale/long_stage distance/equal;do
        rustc --edition 2021 training/beam/$generator.rs -o gen
        ./gen "$side"
    done
    bash training/beam/build_cube_batch.sh front >build.log 2>&1
    echo "$side $CUBE_WIDTH" >built
fi
[[ $(cat built) == "$side $CUBE_WIDTH" ]]
date -u
cube-front/run pure-path-eval joint "$tag"
tar czf equal.tgz host.txt joint/${tag}_{test,summary,work}.csv
date -u
