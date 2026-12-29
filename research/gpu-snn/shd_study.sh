#!/usr/bin/env bash
# Run after shd_fetch.py and shd_build_study.py, one rented single GPU.
set -eu -o pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=$(cd "$1" && pwd)
b=$work/build
cd "$work"
export SNN_RETAIN=31
unset STUDY_GRAPH STUDY_SPLIT SAVE_COUNTS
function request_set() {
    local experiment=$1 mode=$2 variant=$3 part=$4
    shift 4
    local model=native
    if [[ $variant == fits ]]; then model=fits; fi
    echo "SERIES,$experiment"
    "$b/service" "$mode" "$b/$variant/libshd_cuda.so" "$model.f32le" "shd_$part.h5" \
        "$(echo "$part" | tr '[:lower:]' '[:upper:]')" "$experiment" "$@"
}
request_set async-service service async test
request_set clock-service service clock test
request_set fits-service fits fits test
request_set replay replay replay test

for p in train test; do
    request_set direct-$p direct clock "$p"
    request_set split-$p features split "$p"
    if [[ $p == test ]]; then
        SAVE_COUNTS=1 request_set clock-test features clock test
    else
        request_set clock-train features clock train
    fi
done
request_set census census census test clock-test.counts
python3 "$here/shd_readout.py" . split clock direct pooled
STUDY_SPLIT=1 STUDY_GRAPH=1 request_set split-service service split test split-head.f32le
request_set remote-service service clock test clock-head.f32le
# Remove Tensor->CUDA, CUDA->Tensor or both types of interregional arc.
for mask in 29 27 7; do
    SNN_RETAIN=$mask request_set cut-$mask cut split test split-head.f32le
done
