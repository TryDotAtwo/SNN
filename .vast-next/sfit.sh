set -euo pipefail
cd /root/react
trap 'echo $? > sfit.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export SHD_CUBE_PATH=1 SHD_CUBE_FAST_BACKWARD=1 SHD_CUBE_EVENT_TRAIN=1
export CUBE_COPIES=2 CUBE_MMA_GRAD=1 CUBE_CREDIT=local CUBE_QUEUE=1 CUBE_EARLY=0 CUBE_UNROLL=1
export CUBE_AUX_WEIGHT=0 CUBE_SEGMENTS=mixed CUBE_PATH_MODE=integral CUBE_TURN=1
export CUBE_EVENT_FIT=segments25/mixed/out/mixed CUBE_EVENT_OUTPUT=out/task/weights.bin
mkdir -p out/task
tar xf fit-src.tgz
date -u
bash training/beam/build_cube_batch.sh train >fitbuild.log 2>&1
date -u
for i in {1..120};do test -e ../treferences.tgz && break; sleep 3;done
tar xf ../spike-refs.tgz
date -u
timeout 950s cube-train/run pure-path-fit out/task >out/fit.log 2>&1
date -u
tar czf task-out.tgz out/fit.log out/task/epochs.csv out/task/weights.bin out/host.txt
