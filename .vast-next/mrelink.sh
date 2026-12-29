set -euo pipefail
cd /root/react
trap 'echo $? > relink.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export SHD_CUDA_ARCH=sm_89 SHD_CUBE_PATH=1 SHD_CUBE_PACKED_CARRY=1 SHD_CUBE_FAST_INFER=1 SHD_CUBE_EVENT_CELLS=1
export SHD_CUBE_HALF_SLAB=1 SHD_CUBE_LOCK25=1 CUBE_UNROLL=2 CUBE_EARLY=1
bash training/beam/build_cube_batch.sh front link

