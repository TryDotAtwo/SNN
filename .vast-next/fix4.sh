set -euo pipefail
cd /root/react
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export SHD_CUDA_ARCH=sm_89 SHD_CUBE_PATH=1 CUBE_COPIES=2 CUBE_QUEUE=1 CUBE_UNROLL=1 CUBE_EARLY=0
trap 'echo $? > fix.exit' EXIT
sed -i 's/CUDART_INF_F/3.402823466e+38f/g' training/shd/cube_train_io.cuh
SHD_CUBE_FAST_BACKWARD=1 SHD_CUBE_EVENT_TRAIN=1 bash training/beam/build_cube_batch.sh train link >link4.log 2>&1
bash training/beam/scale/run.sh
