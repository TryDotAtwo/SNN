#!/usr/bin/env bash
set -euo pipefail
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export SHD_CUDA_ARCH=sm_89 SHD_CUBE_PATH=1 CUBE_COPIES=2 CUBE_QUEUE=1 CUBE_UNROLL=1 CUBE_EARLY=0
export CUBE_PATH_MODE=integral CUBE_EVENT_TICKS=25 CUBE_LOCAL_MODE=0 CUBE_ROUTE=off CUBE_LOCAL_SKIP=0
if [[ ! -f ready.wide ]];then
  mkdir -p wide
  cp -r training wide/
  (cd wide; touch .cube-experiment-copy;rustc --edition=2021 training/beam/scale/wide.rs -o widen; ./widen)
  cp -r cube-front wide/
  ln -sfn ../.vast-next wide/.vast-next
  (cd wide; SHD_CUBE_PACKED_CARRY=1 SHD_CUBE_FAST_INFER=1 SHD_CUBE_EVENT_CELLS=1 bash training/beam/build_cube_batch.sh front link) >wide.log 2>&1
  touch ready.wide
fi
while [[ ! -f setup.exit ]];do sleep 3;done
[[ -s out/trans/e24/final.bin && -s out/joint/e24/weights.bin ]]
diff <(grep "^fresh_epoch=" out/joint/fit.log) <(grep "^fresh_epoch=" out/trans/fit.log)
mkdir -p out/sweep
run() {
    local m=$1 d=$2 tag=$3
    if [[ -s out/sweep/${tag}_summary.csv ]];then return; fi
    if [[ $m == trans ]];then
        CUBE_GRAPH=1 wide/cube-front/run pure-frontier "$d" "$tag"
    else
        CUBE_GRAPH=0 CUBE_TURN=1 CUBE_EVENT_RESET=0 CUBE_SPIKE_WEIGHTS="$d/weights.bin" wide/cube-front/run pure-path-eval "$d" "$tag"
    fi
    cp "$d"/${tag}_*.csv out/sweep/
}
for epoch in 1 2 4 6 8 10 12 16 20 24;do
    for m in trans joint; do
        CUBE_WIDTH=8 run "$m" "out/$m/e$epoch" "${m}_v${epoch}_w8"
    done
done
export CUBE_ROUTE_PANEL=test CUBE_PER_DEPTH=50
for w in 8 32 128 256;do
    export CUBE_WIDTH=$w
    run trans out/trans trans_w$w
    run joint out/joint joint_w$w
    if [[ $w == 8 ]];then
        CUBE_FRESH_CORE=1 run joint out/joint reset_w$w
        CUBE_SILENCE_PREVIOUS=1 run joint out/joint silent_w$w
    fi
done
tar czf sweep.tgz out/host.txt out/panel* out/{joint,trans}/{fit.log,epochs.csv} out/sweep out/trans/final.bin out/joint/{final.f32le,final.io,weights.bin}
date -u
