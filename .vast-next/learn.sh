set -euo pipefail
cd /root
arm=$1
trap 'echo $? > pipeline.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
tar xf learn-src.tgz
if ! rustc --version; then
  curl --retry 4 --retry-all-errors -fsSL https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init -o rustup-init
  chmod +x rustup-init
  for i in 1 2 3; do ./rustup-init -y --profile minimal && break; done
fi
mkdir -p out
(nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total,power.limit --format=csv; nvcc --version; rustc --version; lscpu | grep "Model name"; df -h /root; free -h) >out/host.txt
grep -q "8.9" out/host.txt
bash training/beam/build_cube_batch.sh train >compile.log 2>&1 &
trainpid=$!
SHD_CUBE_FAST_INFER=1 bash training/beam/build_cube_batch.sh front >fast.log 2>&1 &
fastpid=$!
wait $trainpid
export CUBE_COPIES=2 CUBE_MMA_GRAD=1 SHD_CUBE_FAST_BACKWARD=1
if [[ "$arm" == local ]]; then
  CUBE_STEPS=64 cube-train/run pure-batch scratch >out/full64.log 2>&1
  CUBE_STEPS=64 CUBE_CORE_SAMPLES=2 CUBE_DRIVE_CV=0 cube-train/run pure-batch scratch >out/plain64.log 2>&1
  CUBE_STEPS=64 CUBE_CORE_SAMPLES=2 CUBE_DRIVE_CV=1 cube-train/run pure-batch scratch >out/cv64.log 2>&1
  CUBE_CREDIT=local timeout 500s cube-train/run pure-batch out/local >out/local.log 2>&1
  wait $fastpid
  cube-front/run pure-frontier out/local onelocal >out/local-test.log 2>&1
else
  CUBE_CORE_SAMPLES=2 CUBE_DRIVE_CV=1 timeout 350s cube-train/run pure-batch out/estimate >out/estimate.log 2>&1
  wait $fastpid
  cube-front/run pure-frontier out/estimate estimate >out/estimate-test.log 2>&1
  CUBE_CORE_SAMPLES=2 CUBE_DRIVE_CV=0 timeout 350s cube-train/run pure-batch out/plain >out/plain.log 2>&1
  cube-front/run pure-frontier out/plain plain >out/plain-test.log 2>&1
fi
echo DONE
