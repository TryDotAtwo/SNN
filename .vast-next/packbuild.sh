set -euo pipefail
cd /root/react
trap 'echo $? > pack.exit' EXIT
mkdir -p pack
cd pack
tar xf ../packed-src.tgz
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export CUBE_QUEUE=1 SHD_CUBE_PATH=1 SHD_CUBE_PACKED_CARRY=1 SHD_CUBE_FAST_INFER=1 CUBE_UNROLL=1 CUBE_EARLY=0
bash training/beam/build_cube_batch.sh front
