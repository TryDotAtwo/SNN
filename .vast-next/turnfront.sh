set -euo pipefail
cd /root/react
trap 'echo $? > rebuild.exit' EXIT
tar xf ../turnfront.tgz
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export SHD_CUBE_PATH=1 SHD_CUBE_FAST_BACKWARD=1 SHD_CUBE_PACKED_CARRY=1 SHD_CUBE_FAST_INFER=1
export CUBE_COPIES=2 CUBE_MMA_GRAD=1 CUBE_CREDIT=local CUBE_QUEUE=1 CUBE_EARLY=0 CUBE_UNROLL=1
bash training/beam/build_cube_batch.sh front link
date -u
