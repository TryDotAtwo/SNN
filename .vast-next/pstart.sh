set -euo pipefail
mkdir -p /root/react
cd /root/react
arm=$1
trap 'echo $? > setup.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
tar xf ../route-src.tgz
tar xf ../fast-src.tgz
if ! rustc --version; then
  curl --retry 4 --retry-all-errors -fsSL https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init -o rustup-init
  chmod +x rustup-init
  for i in 1 2 3; do ./rustup-init -y --profile minimal && break; done
fi
mkdir -p out
(nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total,power.limit --format=csv; nvcc --version; rustc --version; lscpu | grep "Model name"; df -h /root; free -h) >out/host.txt
grep -q "8.9" out/host.txt

