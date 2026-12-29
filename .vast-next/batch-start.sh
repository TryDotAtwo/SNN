set -euo pipefail
cd /root
trap 'echo $? > build.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
mkdir -p report
tar xf batch-src.tgz
if ! command -v rustc; then curl --retry 3 -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal;fi
(nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total,power.limit --format=csv; nvcc --version; rustc --version; lscpu | grep "Model name"; df -h /root; free -h; command -v nsys || true; command -v ncu || true) >report/host.txt
grep -q "8.9" report/host.txt
bash training/beam/build_cube_batch.sh train > t.log 2>&1 & pid=$!
bash training/beam/build_cube_batch.sh front > f.log 2>&1 &
pid2=$!
rc=0
wait $pid || rc=1
wait $pid2 || rc=1
exit "$rc"
