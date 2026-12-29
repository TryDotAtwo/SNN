set -euo pipefail
mkdir -p /root/react
cd /root/react
arm=$1
trap 'echo $? > setup.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
tar xf ../route-src.tgz
tar xf ../spike-src.tgz
if ! rustc --version; then
  curl --retry 4 --retry-all-errors -fsSL https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init -o rustup-init
  chmod +x rustup-init
  for i in 1 2 3; do ./rustup-init -y --profile minimal && break; done
fi
mkdir -p out
(nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total,power.limit --format=csv; nvcc --version; rustc --version; lscpu | grep "Model name"; df -h /root; free -h) >out/host.txt
grep -q "8.9" out/host.txt
export SHD_CUBE_PATH=1 CUBE_COPIES=2 CUBE_MMA_GRAD=1 SHD_CUBE_FAST_BACKWARD=1 CUBE_CREDIT=local
export CUBE_QUEUE=1 CUBE_UNROLL=1 CUBE_EARLY=0

export CUBE_AUX_WEIGHT=0 CUBE_SEGMENTS=mixed CUBE_PATH_MODE=integral CUBE_TURN=1

export SHD_CUBE_EVENT_CELLS=1
SHD_CUBE_PACKED_CARRY=1 SHD_CUBE_FAST_INFER=1 bash training/beam/build_cube_batch.sh front >front.log 2>&1 & fp=$!
export SHD_CUBE_TRAIN=1 SHD_CUBE_LOCAL_PARTIALS=1 SHD_CUDA_ARCH=sm_89 SHD_INFERENCE_SCHEDULE=compact SHD_ROUTE_SCALE=64
bash training/shd/build_full.sh cube-train beam-prepare >prep.log 2>&1
wait "$fp"
date -u
