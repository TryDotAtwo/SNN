set -eu
if test "$1" = 1;then c=4;bin=fine;file=data/k4d60.bin;else c=20;bin=speechfull;file=speech/test.bin;fi
g++ -O2 -std=c++17 mask10.cpp -o mask10
until grep -q COMPLETE pair10.log;do sleep 15;done
./mask10 "$c"
for k in aligned rest linear products nocuda notensor nolocal;do
 "$bin"/shd_train_full --model full-adaptive --hidden 1059840 --seed 1 --test "$file" --benchmark-checkpoint "$k.f32le" --benchmark-warmup 32 --out lesion/$k >"$k".log 2>&1
 echo "$k,$(tail -1 lesion/$k/benchmark.csv)"
done
echo COMPLETE
