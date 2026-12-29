set -euo pipefail
mkdir -p /root/react; cd /root/react
job=$1
trap 'echo $? > setup.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
tar xf ../route-src.tgz; tar xf ../ysrc.tgz
mkdir -p out
if ! rustc --version; then
    curl --retry 4 --retry-all-errors -fsSL https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init -o rustup-init
    chmod +x rustup-init
    for i in 1 2 3; do ./rustup-init -y --profile minimal && break;done
fi
(nvidia-smi --query-gpu=name,uuid,driver_version,compute_cap,memory.total,power.limit --format=csv; nvcc --version;rustc --version;lscpu|grep "Model name") >out/host.txt

export SHD_CUDA_ARCH=sm_86

touch .cube-experiment-copy
rustc --edition=2021 training/beam/scale/stage.rs -o stage
./stage "${job:1:1}"
export SHD_CUBE_PATH=1 CUBE_COPIES=1 CUBE_QUEUE=1 CUBE_UNROLL=1 CUBE_EARLY=0
if [[ "$job" == s* ]];then
  SHD_CUBE_FAST_BACKWARD=1 SHD_CUBE_EVENT_TRAIN=1 bash training/beam/build_cube_batch.sh train >train.log 2>&1
else
  sed -n '1,/^fi$/p' training/beam/scale/wide.sh | sed 's/sm_89/sm_86/g' | bash
  sed -i 's/1\.\.=256/1..=4096/g' wide/training/beam/cube_pilot.rs
  sed -n '1,/^fi$/p' training/beam/scale/long.sh | bash
fi
date -u
