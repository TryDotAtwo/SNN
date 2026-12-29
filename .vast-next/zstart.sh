set -euo pipefail
mkdir -p /root/react; cd /root/react
job=$1
trap 'echo $? > setup.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
tar xf ../route-src.tgz; tar xf ../zsrc.tgz
mkdir -p out
if ! rustc --version; then
    curl --retry 4 --retry-all-errors -fsSL https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init -o rustup-init
    chmod +x rustup-init
    for i in 1 2 3; do ./rustup-init -y --profile minimal && break;done
fi
(nvidia-smi --query-gpu=name,uuid,driver_version,compute_cap,memory.total,power.limit --format=csv; nvcc --version;rustc --version;lscpu|grep "Model name") >out/host.txt

export SHD_CUDA_ARCH=sm_89
if [[ "$job" == mem* ]]; then
   bash training/shd/memory.sh "$job"
else
   touch .cube-experiment-copy
   rustc --edition=2021 training/beam/scale/stage.rs -o stage
   ./stage "${job:1:1}"
   bash training/beam/scale/run.sh
fi
