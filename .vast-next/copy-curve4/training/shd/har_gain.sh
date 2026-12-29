#!/usr/bin/env bash
# Single post-hoc diagnosis. Keep the matched experiment intact.
set -euo pipefail
export PATH=$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH
d=panel/har
k=fits-gain4
export SNN_VALID_IDS="$d/data/valid.ids" SNN_OUTPUT_CLASSES=6
export FITS_NEURONS=7168 FITS_FIRST_WIDTH=512 FITS_TILE_WIDTH=6656 FITS_ARCH=86
export FITS_READOUT_LR_SCALE=1 EVENT_CELL_KIND=0 EVENT_INPUT_GAIN=4
bash training/shd/fits_build.sh "$d/bin/$k" >"$d/out/$k-build.log" 2>&1
base=("$d/bin/$k/shd_train" --model full --seed 1 --hidden 7168)
"${base[@]}" --train "$d/data/train.bin" --batch 16 --lr 0.0003 --epochs 4 --out "$d/out/$k" >"$d/out/$k.log" 2>&1
SNN_REPORT_SPIKES=1 "${base[@]}" --test "$d/data/test.bin" --benchmark-checkpoint "$d/out/$k/weights.f32le" --benchmark-warmup 32 --out "$d/out/$k-test" >"$d/out/$k-test.log" 2>&1
tail -1 "$d/out/$k-test/benchmark.csv"
tail -1 "$d/out/$k-test/activity.csv"
tar czf gain-expanded.tgz -C "$d" out/fits-gain4 out/fits-gain4-test out/fits-gain4.log out/fits-gain4-test.log out/fits-gain4-build.log
