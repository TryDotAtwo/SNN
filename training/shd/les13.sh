set -eu
g++ -O2 cut13.cpp -o cut13
until grep -q COMPLETE final13.log;do sleep 5;done
./cut13
for k in far tensor cuda local all;do
 MIX13=1 fast13/shd_train_full --model full-adaptive --hidden 1059840 --seed 1 --test speech/test.bin --benchmark-checkpoint $k.f32le --benchmark-warmup 32 --out cmp13/$k >lesion13.log 2>&1
 echo "$k,$(tail -1 cmp13/$k/benchmark.csv)"
done
echo COMPLETE
