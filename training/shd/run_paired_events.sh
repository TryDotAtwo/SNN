#!/usr/bin/env bash
# Run from the project root on an idle RTX 4090. One task per work directory.
set -euo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
task=$1
mkdir -p data out
export SHD_CUDA_ARCH=sm_89 SHD_INFERENCE_SCHEDULE=packed
export FITS_NEURONS=7168 FITS_FIRST_WIDTH=512 FITS_TILE_WIDTH=6656 FITS_ARCH=89
export FITS_READOUT_LR_SCALE=1
case "$task" in
    speech) export SNN_OUTPUT_CLASSES=20; epochs=12 ;;
    gesture) export SNN_OUTPUT_CLASSES=11; epochs=20 ;;
    *) exit 2 ;;
esac
acquire() {
    local subset=$1 digest=$2 url=$3 alt=${4:-} file=data/$1.gz
    if ! test -s "$file"; then
        for link in "$url" "$alt"; do
            [[ -n $link ]] || continue
            if curl -fLsS --retry 2 --max-time 420 --speed-time 35 --speed-limit 10000 "$link" -o "$file.part" &&
              echo "$digest  $file.part" | md5sum -c -; then
                mv "$file.part" "$file"; break
            fi
        done
    fi
    test -s "$file"
}
raw() {
    if [[ $task == speech ]]; then
        acquire train d47c9825dee33347913e8ce0f2be08b0 https://zenkelab.org/datasets/shd/shd_train.h5.gz & a=$!
        acquire test 3062a80ec0c5719404d5b02e166543b1 https://zenkelab.org/datasets/shd/shd_test.h5.gz & b=$!
    else
        acquire train 3a8f0d4120a166bac7591f77409cb105 https://ndownloader.figshare.com/files/38022171 https://zenodo.org/records/8060604/files/ibmGestureTrain.tar.gz & a=$!
        acquire test 56070e45dadaa85fff82e0fbfbc06de5 https://ndownloader.figshare.com/files/38020584 https://zenodo.org/records/8060604/files/ibmGestureTest.tar.gz & b=$!
    fi
    wait "$a";wait "$b"
}
if [[ ${2:-} == fetch ]]; then raw; exit; fi
if [[ ${2:-} != reuse ]]; then
    bash training/shd/build_full.sh build beam-prepare >out/build.log 2>&1
    bash training/shd/build_full.sh build >out/link.log 2>&1
    bash training/shd/fits_build.sh fits >out/fits-build.log 2>&1
fi
if [[ ! -f data/test.bin || ! -f data/train.bin ]]; then
    raw
    if [[ $task == speech ]]; then
        h5c++ -O3 -std=c++17 training/shd/prepare_shd.cpp -o build/prepare_shd
        for s in train test; do
            gzip -dc data/$s.gz >data/$s.h5
            build/prepare_shd "$s" data/$s.h5 data/$s.bin 140
        done
    else
        c++ -O3 -std=c++17 training/shd/prepare_gesture.cpp -o build/prepare_gesture
        # Work a split at a time. Only clean the private extraction tree.
        work=$(mktemp -d "$PWD/data/dvs.XXXXXXXX")
        for s in train test; do
            tar xzf "data/$s.gz" -C "$work"
            build/prepare_gesture "$work" "$s"
            mv "$work/$s.bin" "$work/$s.tsv" data/
            rm -rf -- "$work/ibmGesture${s^}"
        done
        mv "$work/train.users" data/
        rmdir "$work"
    fi
fi
for backend in native fits; do
    if [[ $backend == native ]]; then
        runner=build/shd_train_full; model=full-adaptive; width=1059840
    else
        runner=fits/shd_train; model=full; width=7168
    fi
    base=("$runner" --model "$model" --seed 1 --hidden "$width")
    if ! test -s "out/$backend/summary.txt"; then
        "${base[@]}" --train data/train.bin --batch 16 --lr 0.0003 --epochs "$epochs" \
           --out "out/$backend" >"out/$backend.log" 2>&1
    fi
    if ! test -s "out/$backend-test/benchmark.csv"; then
        "${base[@]}" --test data/test.bin --benchmark-checkpoint "out/$backend/weights.f32le" \
           --benchmark-warmup 32 --out "out/$backend-test" >"out/$backend-test.log" 2>&1
    fi
    tail -1 "out/$backend-test/benchmark.csv"
done
