#!/usr/bin/env bash
# From the repository root, with cube-front/run already built (CUBE_TURNS.md).
set -euo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
cube=results/beam/cube3
t=$cube/turn25
mkdir -- "${1:?new output directory}"
d=$(cd -- "$1" && pwd -P)
p=$d/paired
mkdir -p "$d/bin" "$p"/{curves,out/{mixed,turnraw,turntrace,trans}}
cp "$cube/segments25/mixed/out/mixed/"final.{io,f32le} "$p/out/mixed/"
cp "$cube/path25/paired/out/trans/final.bin" "$p/out/trans/"
cp "$cube/route25/large/paired/out/trans/transgraph_large_test.csv" "$p/out/trans/"
cp "$cube/route25/large/paired/curves/counts.bin" "$p/curves/"
cp "$t/maps.bin" "$p/"
ln -s "$PWD/$cube/path25/paired" "$p/panel"
for arm in turnraw turntrace; do
    src="$t/$arm/out/$arm"
    if [[ -n ${CUBE_RETRAINED:-} ]]; then src="$CUBE_RETRAINED/$arm"; fi
    cp "$src/"final.{io,f32le} "$p/out/$arm/"
done
bash training/beam/eval_cube_turns.sh "$p"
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
