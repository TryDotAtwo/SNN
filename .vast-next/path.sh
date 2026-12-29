set -euo pipefail
cd /root
arm=$1
trap 'echo $? > pipeline.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
tar xf path-src.tgz
if ! rustc --version; then
  curl --retry 4 --retry-all-errors -fsSL https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init -o rustup-init
  chmod +x rustup-init
  for i in 1 2 3; do ./rustup-init -y --profile minimal && break; done
fi
mkdir -p out
(nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total,power.limit --format=csv; nvcc --version; rustc --version; lscpu | grep "Model name"; df -h /root; free -h) >out/host.txt
grep -q "8.9" out/host.txt
export SHD_CUBE_PATH=1 CUBE_COPIES=2 CUBE_MMA_GRAD=1 SHD_CUBE_FAST_BACKWARD=1 CUBE_CREDIT=local
export CUBE_QUEUE=1 CUBE_UNROLL=1 CUBE_EARLY=0
bash training/beam/build_cube_batch.sh train >compile.log 2>&1 &
tp=$!
if [[ "$arm" == walk ]]; then
  bash training/beam/build_cube_batch.sh front >front.log 2>&1 &
  fp=$!
  mkdir -p optimized
  tar xf path-src.tgz -C optimized
  (cd optimized && SHD_CUBE_FAST_INFER=1 SHD_CUBE_PATH=0 bash training/beam/build_cube_batch.sh front) >opt.log 2>&1 &
  op=$!
fi
wait "$tp"
if [[ "$arm" == walk ]]; then
  CUBE_PATH_ORDER=1 timeout 1000s cube-train/run pure-batch out/walk >out/train.log 2>&1
else
  export CUBE_PATH_MODE="$arm"
  if [[ "$arm" == integral ]]; then export CUBE_COMPARE_GRAD=1; fi
  timeout 1200s cube-train/run pure-path-fit "out/$arm" >out/train.log 2>&1
fi
tar czf "$arm.tgz" "out/$arm"/{final.io,final.f32le,epochs.csv} out/{train.log,host.txt}
if [[ "$arm" == walk ]]; then wait "$fp"; wait "$op"; fi
echo DONE
