set -euo pipefail
mkdir -p /root/react
cd /root/react
arm=$1
trap 'echo $? > setup.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
tar xf ../route-src.tgz
tar xf ../fsrc.tgz
if ! rustc --version; then
  curl --retry 4 --retry-all-errors -fsSL https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init -o rustup-init
  chmod +x rustup-init
  for i in 1 2 3; do ./rustup-init -y --profile minimal && break; done
fi
mkdir -p out
(nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total,power.limit --format=csv; nvcc --version; rustc --version; lscpu | grep "Model name"; df -h /root; free -h) >out/host.txt
grep -q "8.9" out/host.txt
sed -i "s/\r$//" training/beam/train_cube_joint.sh
export SHD_CUDA_ARCH=sm_89 SHD_CUBE_PATH=1
SHD_CUBE_FAST_BACKWARD=1 SHD_CUBE_EVENT_TRAIN=1 bash training/beam/build_cube_batch.sh train >fixed-build.log 2>&1
CUBE_EVENT_MASKS=out/fixed09.hex bash training/beam/train_cube_joint.sh out/static joint
tar czf static9.tgz out/host.txt out/fixed09.hex fixed-build.log out/static/{final.io,final.f32le,weights.bin,perm.bin,fit.log,epochs.csv}

