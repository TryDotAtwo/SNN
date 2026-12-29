set -eu
g++ -O3 refit13.cpp -llapacke -lopenblas -o refit13
export OPENBLAS_NUM_THREADS=4
for m in far cuda tensor all;do
 for f in train test;do
 speechfull/shd_train_full --model full-adaptive --hidden 1059840 --seed 1 --test speech/$f.bin --benchmark-checkpoint $m.f32le --benchmark-warmup 8 --out diag/$m-$f >$m-$f.log 2>&1
 mv states.bin $m-$f.bin
 done
 ./refit13 $m >>refit.csv
 tail -3 refit.csv
 ./deploy13 $m blend
 MIX13=1 fast13/shd_train_full --model full-adaptive --hidden 1059840 --seed 1 --test speech/test.bin --benchmark-checkpoint $m-blend.f32le --benchmark-warmup 32 --out cmp13/$m-refit >latest-fit.log 2>&1
 echo "$m,$(tail -1 cmp13/$m-refit/benchmark.csv)"
done
echo COMPLETE
