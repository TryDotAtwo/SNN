set -euo pipefail
cd /root
trap 'echo $? > q.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export SHD_CUDA_ARCH=sm_89 SHD_ROUTE_SCALE=64
tar xf cube-core.tgz
mkdir -p fine
nvidia-smi --query-gpu=name,driver_version --format=csv >fine/gpu.csv
lscpu | grep 'Model name:' >fine/cpu.txt
bash training/beam/build_cube.sh cuda > build.log 2>&1
bash training/beam/build_cube_pure.sh
timeout 1350s ./cube-build/cube_pure pure-fit fine
./cube-build/cube_pure pure-eval fine fine
rustc --edition 2021 -O training/beam/cube_weight_stats.rs -o cube-build/weights
cube-build/weights --route-scale=64 fine/initial.f32le fine/final.f32le > fine/weights.csv
tar czf fine.tgz fine/*.csv fine/*.txt fine/final.f32le fine/final.io
