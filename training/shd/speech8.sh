#!/usr/bin/env bash
set -eu
until grep -q READY setup.log;do sleep 5;done
sed '/^head -10 base.sh/,$d' train8.sh >patch8
bash patch8
unset SNN_VALID_IDS
set -euo pipefail
export PATH=/root/.cargo/bin:$PATH DEBIAN_FRONTEND=noninteractive
mkdir -p speech
if ! which h5c++;then apt-get -o Acquire::Retries=3 update -qq;apt-get -o Acquire::Retries=3 install -y -qq libhdf5-dev;fi
h5c++ -O2 -std=c++17 training/shd/prepare_shd.cpp -o speech/prepare
for split in train test;do
 if ! test -s speech/$split.bin;then
 curl -fsSL --retry 4 https://zenkelab.org/datasets/shd/shd_$split.h5.gz -o speech/$split.gz
 if test $split = train;then h=d47c9825dee33347913e8ce0f2be08b0;else h=3062a80ec0c5719404d5b02e166543b1;fi
 echo "$h  speech/$split.gz"|md5sum -c
 gzip -dc speech/$split.gz >speech/$split.h5
 speech/prepare $split speech/$split.h5 speech/$split.bin 140
 fi
done
echo DATA_READY
head -10 base.sh >build8;echo done >>build8
sed 's/SNN_OUTPUT_CLASSES=4/SNN_OUTPUT_CLASSES=20/g;s/for k in fine;/for k in speechfull;/;s/test \$k = fine/test $k = speechfull/' build8 >buildspeech
bash buildspeech

b=(speechfull/shd_train_full --model full-adaptive --hidden 1059840 --seed 1)
mkdir -p out
for k in raw full;do
 unset RAW8
 if test $k = raw;then export RAW8=1;fi
 "${b[@]}" --train speech/train.bin --batch 16 --epochs 8 --lr .0001 --out out/$k >$k-train.log 2>&1
 "${b[@]}" --test speech/test.bin --benchmark-checkpoint out/$k/weights.f32le --benchmark-warmup 32 --out panel/$k >$k-bench.log 2>&1
 echo "$k,$(tail -1 panel/$k/benchmark.csv)"
done
NO8=1 "${b[@]}" --test speech/test.bin --benchmark-checkpoint out/full/weights.f32le --benchmark-warmup 32 --out panel/disabled >disabled-bench.log 2>&1
echo "disabled,$(tail -1 panel/disabled/benchmark.csv)"
echo COMPLETE
