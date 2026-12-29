#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
build() { rustc --edition=2021 -C target-cpu=native -O ring.rs -o run23 "$@"; }
for n in 32 64 128 gru16 gru32; do
 opts=()
 case "$n" in
  32|128) opts=(--cfg "width$n");;
  gru16) opts=(--cfg gru16);;
  gru32) opts=(--cfg width32 --cfg gru32);;
 esac
 build "${opts[@]}"
 suffix=$n
 if [[ "$n" == 64 ]]; then suffix=23; fi
 prefix=ring
 if [[ "$n" == gru* ]]; then prefix=; fi
 ./run23 >"$prefix$suffix.csv"
 ./run23 --stress >"stress$suffix.csv"
 if [[ "$n" != 32 ]]; then ./run23 --delay >"delay$n.csv"; fi
 if [[ "$n" == 128 || "$n" == gru32 ]]; then
   build "${opts[@]}" --cfg skip --cfg replay
   ./run23 --delay >"replay-skip$n.csv"
   build "${opts[@]}" --cfg skip
   ./run23 >"skip$n.csv"
   ./run23 --delay >"train-skip$n.csv"
 fi
done
