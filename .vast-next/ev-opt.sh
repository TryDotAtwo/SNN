set -euo pipefail
cd /root/react
mkdir -p opt
cd opt
trap 'echo $? > ../opt.exit' EXIT
tar xf ../../event-src.tgz
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export SHD_CUBE_PATH=0 SHD_CUBE_FAST_INFER=1 CUBE_UNROLL=1 CUBE_EARLY=0
bash training/beam/build_cube_batch.sh front
