#!/usr/bin/env bash
set -euo pipefail
[[ -f .cube-experiment-copy ]]
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
trap 'echo $? > long.exit' EXIT
export CUBE_COPIES=2 CUBE_QUEUE=1 CUBE_UNROLL=1 CUBE_EARLY=0
export CUBE_PATH_MODE=integral CUBE_EVENT_TICKS=25 CUBE_LOCAL_MODE=0 CUBE_ROUTE=off CUBE_LOCAL_SKIP=0
if [[ ! -x wide/cube-front/long ]];then
   mkdir -p extended
   cp -r wide/training extended/
   cp training/beam/scale/long*.rs extended/
   (
    cd extended
    touch .cube-experiment-copy
    rustc --edition=2021 long_stage.rs -o prep
    ./prep
    rustc --edition 2021 -O --cfg native_snn --cfg pure_cube --cfg cube_path --cfg cube_frontier --cfg cube_gpu_io --cfg matched_cube -L native=../wide/cube-front -l dylib=shd_cuda -l dylib=cube_big -C 'link-arg=-Wl,-rpath,$ORIGIN' training/beam/cube_pilot.rs -o ../wide/cube-front/long
   ) >longcompile.log 2>&1
fi
mkdir -p out/long
for w in 8 32 128 256;do
    export CUBE_WIDTH=$w
    for m in trans joint; do
        tag=${m}_long_w$w
        if [[ -f out/long/${tag}_test.csv ]]; then continue;fi
        date -u
        if [[ $m == trans ]];then
            CUBE_GRAPH=1 wide/cube-front/long pure-frontier out/trans "$tag"
        else
            CUBE_GRAPH=0 CUBE_TURN=1 CUBE_EVENT_RESET=0 CUBE_SPIKE_WEIGHTS=out/joint/weights.bin wide/cube-front/long pure-path-eval out/joint "$tag"
        fi
        cp out/$m/${tag}_*.csv out/long/
    done
done
tar czf long.tgz out/long out/hard*.csv
date -u
