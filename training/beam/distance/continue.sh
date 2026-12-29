#!/usr/bin/env bash
set -euo pipefail
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export SHD_CUDA_ARCH=sm_86 SHD_CUBE_PATH=1 CUBE_COPIES=1 CUBE_QUEUE=1 CUBE_UNROLL=1 CUBE_EARLY=0
export CUBE_PATH_MODE=integral CUBE_EVENT_TICKS=25 CUBE_LOCAL_MODE=0 CUBE_ROUTE=off CUBE_LOCAL_SKIP=0

job=$1
root=$PWD
trap 'echo $? > "$root/deep.exit"' EXIT
[[ -f .cube-experiment-copy && ! -e deep.exit ]]
[[ $(cat setup.exit) == 0 && -s base/trans/final.bin && -s base/joint/weights.bin ]]
export CUBE_EPOCHS=56
if [[ "$job" == t* ]];then
    cd wide
    [[ -e .cube-experiment-copy ]]
fi
if [[ ! -e resumed26 ]]; then
    rustc --edition=2021 training/beam/distance/resume.rs -o resume
    ./resume
    touch resumed26
fi
date -u
if [[ "$job" == s* ]];then
    mkdir -p out/joint
    export SHD_CUBE_FAST_BACKWARD=1 SHD_CUBE_EVENT_TRAIN=1
    bash training/beam/build_cube_batch.sh train link >deepbuild.log 2>&1
    export CUBE_MMA_GRAD=1 CUBE_CREDIT=full CUBE_CORE_SAMPLES=32
    export CUBE_SEGMENTS=mixed CUBE_TURN=1 CUBE_EVENT_JOINT=1 CUBE_AUX_WEIGHT=0
    export CUBE_NEXT_WEIGHT=1 CUBE_EVENT_OUTPUT=out/joint/weights.bin
    cube-train/run pure-path-fit out/joint >out/joint/fit.log 2>&1
    tar czf joint.tgz out/host.txt out/joint/{fit.log,epochs.csv,weights.bin,final.io,final.f32le}
else
    bash training/beam/build_cube_batch.sh front rust >../deepbuild.log 2>&1
    cd ..
    mkdir -p out/trans
    CUBE_PATH_ORDER=1 wide/cube-front/run pure-big-fit out/trans >out/trans/fit.log 2>&1
    tar czf trans.tgz out/host.txt out/trans/{fit.log,epochs.csv,final.bin}
fi
date -u
