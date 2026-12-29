#!/usr/bin/env bash
set -euo pipefail

repository=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
workspace=${BEAM_WORKSPACE:-"$repository"}
output="$workspace/results"
build="$workspace/build"
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"
export SHD_INFERENCE_SCHEDULE=compact
mkdir -p "$output"

case ${1:?usage: run.sh prepare | run CHECKPOINT WIDTH BUDGET EPOCHS [STARTS_PER_EPOCH [PREVIOUS_RUN]]} in
    prepare)
        bash "$repository/training/shd/build_full.sh" "$build" beam-prepare
        ;;
    run)
        checkpoint=${2:?required warm-start checkpoint}
        width=${3:?required beam width}
        budget=${4:?required parent expansion budget}
        epochs=${5:?required epoch count}
        nvidia-smi --query-gpu=name,uuid,memory.total,power.limit,driver_version --format=csv >"$output/device.csv"
        bash "$repository/training/shd/build_full.sh" "$build" beam-link
        "$build/beam_train" "$checkpoint" "$output" "$width" "$budget" "$epochs" "${@:6}"
        ;;
    *)
        printf 'expected prepare or run\n' >&2
        exit 2
        ;;
esac
