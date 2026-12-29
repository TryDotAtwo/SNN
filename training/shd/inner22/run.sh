set -eu
run(){
 name=$2-$3
 ./mask "$2" "$3" masked >>out22/links.csv
 SNN_REPORT_SPIKES=1 "$1"/shd_train_full --model full-adaptive --hidden 1059840 --seed 1 --test speech/test.bin --benchmark-checkpoint masked --benchmark-warmup 32 --out out22/$name >out22/$name.log 2>&1
 echo "$name"; tail -1 out22/$name/benchmark.csv
}
run high22 sparse -2
run high22 sparse 0
for k in -1 0 32 1 16 4 24 2 12 8 28 6 20;do run fast22 dense $k;done
echo DONE
