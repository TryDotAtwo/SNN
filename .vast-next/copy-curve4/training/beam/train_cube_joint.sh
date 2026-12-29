#!/usr/bin/env bash
# Run after building the training binary. Each arm starts from a fresh model.
set -euo pipefail
dest=${1:?new training directory}
arm=${2:?core or joint}
case $arm in
  core) export CUBE_NEXT_WEIGHT=0 ;;
  joint) export CUBE_NEXT_WEIGHT=1 ;;
  *) exit 2 ;;
esac
unset CUBE_EVENT_FIT CUBE_TURN_TRACE CUBE_LOCAL_MODE CUBE_ROUTE CUBE_STEPS CUBE_PREFIX_STEPS
export CUBE_COPIES=2 CUBE_MMA_GRAD=1 CUBE_CREDIT=full CUBE_CORE_SAMPLES=32
export CUBE_QUEUE=1 CUBE_UNROLL=1 CUBE_EARLY=0 CUBE_EPOCHS=10
export CUBE_AUX_WEIGHT=0 CUBE_SEGMENTS=mixed CUBE_PATH_MODE=integral CUBE_TURN=1
export CUBE_EVENT_JOINT=1 CUBE_EVENT_OUTPUT="$dest/weights.bin"
mkdir -- "$dest"
cube-train/run pure-path-fit "$dest" >"$dest/fit.log" 2>&1
rustc --edition=2021 -O training/beam/cube_spike_project.rs -o "$dest/project"
"$dest/project" "$dest/weights.bin" "$dest/top.bin" "$dest/perm.bin"
