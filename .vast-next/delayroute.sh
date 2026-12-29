set -euo pipefail
cd /root/react
trap 'echo $? > late.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export SHD_CUBE_PATH=1 CUBE_COPIES=2 CUBE_MMA_GRAD=1 SHD_CUBE_FAST_BACKWARD=1 CUBE_CREDIT=local
export CUBE_QUEUE=1 CUBE_UNROLL=1 CUBE_EARLY=0
export CUBE_AUX_WEIGHT=0 CUBE_LOCAL_CACHE=1 CUBE_SEGMENTS=mixed CUBE_PATH_MODE=integral
mkdir -p out/late32
export CUBE_ROUTE_FILE=out/late32/final.gate CUBE_ROUTE=learn CUBE_ROUTE_K=32 CUBE_ROUTE_DENSE_STEPS=3584
cp cube_path_driver.cuh training/shd/cube_path_driver.cuh
bash training/beam/build_cube_batch.sh train link >latebuild.log 2>&1
timeout 600s cube-train/run pure-path-fit out/late32 >out/late.log 2>&1
tar czf late32.tgz out/late32/final.* out/late32/epochs.csv out/late.log out/host.txt
date -u
