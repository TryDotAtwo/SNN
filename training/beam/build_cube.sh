#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/../..
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"
build="$PWD/cube-build"
mkdir -p "$build"
if [[ "$1" == cuda ]]; then
   nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
   rustc --version
   nvcc --version
   export SHD_INFERENCE_SCHEDULE=compact
   bash training/shd/build_full.sh "$build" beam-prepare
   bash training/shd/build_full.sh "$build" beam-link
elif [[ "$1" == train || "$1" == train-next || "$1" == holdout || ( "$1" == solve && "$3" == residual ) ]]; then
   rustc --edition=2021 -O --cfg native_snn training/beam/cube_pilot.rs \
        -L "native=$build" -l dylib=shd_cuda -C 'link-arg=-Wl,-rpath,$ORIGIN' -o "$build/cube_pilot"
   if [[ "$1" == solve || "$1" == holdout ]]; then
       "$build/cube_pilot" "$@"
   elif [[ "$1" == train-next ]]; then
       "$build/cube_pilot" hybrid-next "$2" "$3"
   else
       "$build/cube_pilot" hybrid "$2" "$3"
   fi
elif [[ "$1" == base || "$1" == base-fresh || "$1" == solve ]]; then
   rustc --edition=2021 -O training/beam/cube_pilot.rs -o "$build/cube_base"
   "$build/cube_base" "$@"
else
   echo 'usage: build_cube.sh cuda | base DIR | base-fresh DIR | train DIR WARM | train-next DIR WARM | holdout DIR FROZEN | solve DIR direct|residual FACELETS' >&2
   exit 2
fi
