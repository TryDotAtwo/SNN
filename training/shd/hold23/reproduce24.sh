#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for arch in snn gru;do
 for n in 4 8 16 32 64 128;do
    flags=()
    if [[ $arch == gru ]];then
        case "$n" in
          4|8) flags=(--cfg microgru --cfg width$n);;
          16) flags=(--cfg gru16);;
          32) flags=(--cfg gru32 --cfg width32);;
          *) continue;;
        esac
    elif [[ $n != 64 ]];then flags=(--cfg width$n);fi
    rustc --edition=2021 -C target-cpu=native -O ring.rs "${flags[@]}" -o run24
    local_keys=()
    name=micro24-$arch$n
    case "$arch$n" in
      snn4|gru4) local_keys=(1);;
      snn8|gru8) local_keys=(1 2);;
      snn16) local_keys=(2 4);;
      snn32) local_keys=(4 8);;
      snn*) name=cap24-$n;;
      gru*) name=cap24-gru$n;;
    esac
    ./run24 --capacity "${local_keys[@]}" >"$name.csv"
    if (( n <= 8 ));then
        ./run24 --online >online24-$arch$n.csv
        ./run24 --online --jitter >jitter24-$arch$n.csv
    fi
 done
done
