set -euo pipefail
mkdir -p /root/react
cd /root/react
arm=$1
trap 'echo $? > setup.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
tar xf ../route-src.tgz
tar xf ../isrc.tgz
if ! rustc --version; then
  curl --retry 4 --retry-all-errors -fsSL https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init -o rustup-init
  chmod +x rustup-init
  for i in 1 2 3; do ./rustup-init -y --profile minimal && break; done
fi
mkdir -p out
(nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total,power.limit --format=csv; nvcc --version; rustc --version; lscpu | grep "Model name"; df -h /root; free -h) >out/host.txt
grep -q "8.9" out/host.txt
export SHD_CUDA_ARCH=sm_89 SHD_CUBE_PATH=1 SHD_CUBE_PACKED_CARRY=1 SHD_CUBE_FAST_INFER=1 SHD_CUBE_EVENT_CELLS=1
export SHD_CUBE_HALF_SLAB=1 SHD_CUBE_LOCK25=1 CUBE_UNROLL=2 CUBE_EARLY=1
bash training/beam/build_cube_batch.sh front >front.log 2>&1
for i in {1..180}; do test -f data.ready && break; sleep 3; done
bash training/beam/eval_cube_incremental.sh . >bench.log 2>&1
tar czf bench.tgz out/{trans,joint}/*_{summary,test}.csv out/joint/*_work.csv out/host.txt front.log bench.log

