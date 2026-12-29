set -euo pipefail
trap 'echo $? > setup.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
tar xf cube-core.tgz
if ! command -v rustc; then
  curl --retry 2 -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal
fi
bash training/beam/build_cube.sh cuda
