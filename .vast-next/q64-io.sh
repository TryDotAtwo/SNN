set -euo pipefail
cd /root
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export SHD_CUDA_ARCH=sm_89 SHD_ROUTE_SCALE=64 SHD_INFERENCE_SCHEDULE=compact
trap 'echo $? > io.exit' EXIT
tar xf io.tgz
mkdir -p gpu counts
cp cube-build/*.o gpu/
build_io() {
  local dest=$1
  if [[ $dest == counts ]]; then
    export SHD_CUBE_COUNTS=1
    bash training/shd/build_full.sh counts beam-prepare > counts/build.log 2>&1
  fi
  bash training/shd/build_full.sh "$dest" beam-link >> "$dest/build.log" 2>&1
  rustc --edition=2021 -O --cfg native_snn --cfg pure_cube --cfg cube_gpu_io training/beam/cube_pilot.rs -L "native=$PWD/$dest" -l dylib=shd_cuda -C 'link-arg=-Wl,-rpath,$ORIGIN' -o "$dest/eval"
}
build_io counts &
pid=$!
build_io gpu
wait $pid
