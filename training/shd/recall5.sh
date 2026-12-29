#!/bin/bash
set -eu
export PATH="$HOME/.cargo/bin:$PATH"
export SNN_OUTPUT_CLASSES=4 FITS_ARCH=86 FITS_READOUT_LR_SCALE=1 EVENT_CELL_KIND=1
export SNN_VALID_IDS="$PWD/held"
seq 4608 5119 >held
rustc -O async_recall.rs -o generate5
./generate5
for n in 1792 7168; do
 export FITS_NEURONS=$n FITS_FIRST_WIDTH=$((n/14)) FITS_TILE_WIDTH=$((n-n/14))
 for mode in 1 2; do
  k=n${n}m${mode}
  NVCC_PREPEND_FLAGS="-DRECALL_MODE=$mode" bash fits_build.sh "$k"
  b=("$k/shd_train" --model full --hidden "$n" --seed 1)
  "${b[@]}" --train data/train.bin --batch 16 --lr .0003 --epochs 8 --out "out/$k" >"$k.log" 2>&1
  for f in data/k*.bin;do
   d=panel/$k-$(basename "$f" .bin)
   "${b[@]}" --test "$f" --benchmark-checkpoint "out/$k/weights.f32le" --benchmark-warmup 32 --out "$d" >bench.log 2>&1
   echo "$d,$(tail -1 "$d/benchmark.csv")"
  done
 done
done
echo COMPLETE
