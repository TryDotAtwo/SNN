set -euo pipefail
cd /root
trap 'echo $? > build.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
mkdir -p report
tar xf batch-src.tgz
if ! command -v rustc; then curl --retry 3 -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal;fi
(nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total,power.limit --format=csv; nvcc --version; rustc --version; lscpu | grep "Model name"; df -h /root; free -h; command -v nsys || true; command -v ncu || true) >report/host.txt
grep -q "8.9" report/host.txt
bash training/beam/build_cube_batch.sh "$1" > "$1-build.log" 2>&1
