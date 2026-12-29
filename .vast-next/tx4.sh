set -euo pipefail
mkdir -p /root/react/transformer;cd /root/react/transformer
trap 'echo $? > trans.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
tar xf ../../route-src.tgz;tar xf ../../zsrc.tgz
mkdir -p out/trans
cp ../out/host.txt out/trans-host.txt
touch .cube-experiment-copy
rustc --edition=2021 training/beam/scale/stage.rs -o stage
./stage 4
export SHD_CUDA_ARCH=sm_89 SHD_CUBE_PATH=1 CUBE_COPIES=2 CUBE_QUEUE=1 CUBE_UNROLL=1 CUBE_EARLY=0
SHD_CUBE_PACKED_CARRY=1 SHD_CUBE_FAST_INFER=1 SHD_CUBE_EVENT_CELLS=1 bash training/beam/build_cube_batch.sh front >front.log 2>&1
CUBE_PATH_ORDER=1 cube-front/run pure-big-fit out/trans >out/trans/fit.log 2>&1
tar czf trans.tgz out/trans-host.txt out/trans/{fit.log,epochs.csv,final.bin,e*/final.bin}
date -u
