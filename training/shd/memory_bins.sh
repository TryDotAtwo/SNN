#!/usr/bin/env bash
set -euo pipefail
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export SNN_OUTPUT_CLASSES=4 FITS_NEURONS=7168 FITS_FIRST_WIDTH=512 FITS_TILE_WIDTH=6656 FITS_ARCH=89 FITS_READOUT_LR_SCALE=1
trap 'echo $? > bins.exit' EXIT
cp -r training/shd binned
rustc --edition=2021 -O training/shd/memory_bins.rs -o make_bins
./make_bins
for k in fits lif;do
  kind=0;if [[ $k == lif ]];then kind=1;fi
  EVENT_CELL_KIND=$kind bash binned/fits_build.sh "binned/bin/$k" >binned/$k-build.log 2>&1
  base=("binned/bin/$k/shd_train" --model full --hidden 7168 --seed 1)
  "${base[@]}" --train data/train.bin --batch 16 --lr 0.0003 --epochs 8 --out "binned/$k" >"binned/$k.log" 2>&1
  SNN_REPORT_SPIKES=1 "${base[@]}" --test data/test.bin --benchmark-checkpoint "binned/$k/weights.f32le" --benchmark-warmup 32 --out "binned/$k-test" >"binned/$k-test.log" 2>&1
  tail -1 binned/$k-test/benchmark.csv
done
tar czf binned.tgz binned/{fits,lif}{,-test} binned/*.log
date -u
