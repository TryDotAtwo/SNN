#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH=$HOME/.cargo/bin:$PATH
export SNN_OUTPUT_CLASSES=4 FITS_ARCH=86 FITS_READOUT_LR_SCALE=1 EVENT_CELL_KIND=1
export SNN_VALID_IDS=$PWD/held23
seq 5120 6143 >held23
rustc -O hold23/events.rs -o generate23
./generate23
mkdir -p panel23
for n in 1792 7168;do
 export FITS_NEURONS=$n FITS_FIRST_WIDTH=$((n/14)) FITS_TILE_WIDTH=$((n-n/14))
 for mode in 4 3 5 6;do
  tag=n${n}m${mode}
  NVCC_PREPEND_FLAGS="-DRECALL_MODE=$mode" bash fits_build.sh "build23/$tag"
  b=("build23/$tag/shd_train" --model full --hidden "$n" --seed 1)
  "${b[@]}" --train hold23/train.bin --batch 16 --lr .0003 --epochs 8 --out "panel23/$tag" >"panel23/$tag.log" 2>&1
  for split in short mid long one two;do
   d=panel23/$tag-$split
   SNN_REPORT_SPIKES=1 "${b[@]}" --test hold23/$split.bin --benchmark-checkpoint "panel23/$tag/weights.f32le" --benchmark-warmup 32 --out "$d" >"$d.log" 2>&1
   echo "$d,$(tail -1 "$d/benchmark.csv")"
  done
 done
done
