#!/usr/bin/env bash
set -euo pipefail
sources=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if (( $# != 2 )); then
  printf 'usage: bash %s /path/to/libtorch /path/to/build\n' "$0" >&2
  exit 1
fi
mkdir -p "$2/configure"
build=$(cd "$2" && pwd)
torch=$(cd "$1" && pwd)
cp "$sources/spikcommander.cmake" "$build/configure/CMakeLists.txt"
cmake -S "$build/configure" -B "$build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DSPIK_SOURCE_DIR="$sources" \
  -DCMAKE_PREFIX_PATH="$torch" \
  -DSPIK_WITH_CUDA="${SPIK_WITH_CUDA:-ON}" \
  -DCMAKE_CUDA_ARCHITECTURES="${SPIK_CUDA_ARCH:-86}"
cmake --build "$build" --parallel "${SPIK_BUILD_JOBS:-2}"
