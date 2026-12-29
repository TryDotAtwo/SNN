#!/usr/bin/env bash
# From the repository root, with cube-front/run already built (CUBE_SPIKES.md).
set -euo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
cube=results/beam/cube3
mkdir -- "${1:?new output directory}"
d=$(cd -- "$1" && pwd -P)
p=$d/paired
mkdir -p "$d/bin" "$p"/{turn25,spike25/plasticity,out/{mixed,trans,task}}
cp "$cube/segments25/mixed/out/mixed/"final.{io,f32le} "$p/out/mixed/"
cp "$cube/route25/large/paired/out/trans/transgraph_large_test.csv" "$p/out/trans/"
cp "$cube/turn25/maps.bin" "$p/turn25/"
weights=${CUBE_RETRAINED:-$cube/spike25}
cp "$weights/plasticity/weights.bin" "$p/spike25/plasticity/"
cp "$weights/out/task/weights.bin" "$p/out/task/"
rustc --edition=2021 -O training/beam/cube_spike_project.rs -o "$d/bin/project"
"$d/bin/project" "$p/out/task/weights.bin" "$p/out/task/top.bin" "$p/out/task/perm.bin"
ln -s "$PWD/$cube/path25/paired" "$p/panel"
bash training/beam/eval_cube_spikes.sh "$p"
for tool in cube_turn_report cube_move_report cube_turn_steps; do
    rustc --edition=2021 -O "training/beam/$tool.rs" -o "$d/bin/$tool"
done
pairs=()
for f in "$p"/out/*/*_summary.csv; do
    name=${f##*/}
    pairs+=("${name%_summary.csv}=${f%_summary.csv}_test.csv")
done
"$d/bin/cube_turn_report" "$d" "${pairs[@]}"
"$d/bin/cube_move_report" "$p"/out/*/*_probe.csv >"$d/response.csv"
"$d/bin/cube_turn_steps" "$p"/out/*/*_script.csv >"$d/scripted.csv"
