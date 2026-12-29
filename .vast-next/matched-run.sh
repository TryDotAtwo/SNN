set -euo pipefail
cd /root
trap 'echo $? > m.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
tar xf matched-src.tgz
tar xf pureruntime.tgz
mkdir -p matched
nvidia-smi --query-gpu=name,driver_version --format=csv >matched/gpu.csv
lscpu | grep 'Model name:' >matched/cpu.txt
if ! command -v rustc; then curl --retry 3 -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal;fi
bash training/beam/build_cube_matched.sh >mbuild.log 2>&1
timeout 680s ./cube-build/cube_big pure-big-fit matched
tar czf matched.tgz matched/*.csv matched/*.txt matched/final.bin cube-build/cube_big cube-build/libcube_big.so m.log
