set -eu
until grep -q COMPLETE cross11.log;do sleep 5;done
sed 's/out\/full/exp11\/full/g' mask10.cpp >mask11.cpp
g++ -O2 mask11.cpp -o mask11
./mask11 4
for k in aligned rest linear products nocuda notensor nolocal direct external;do
 unset RAW8
 bin=clipbin;w=$k.f32le
 if test $k = direct;then export RAW8=1;bin=extbench;w=mem8/out/ctrl/weights.f32le;fi
 if test $k = external;then bin=extbench;w=mem8/out/full/weights.f32le;fi
 for f in fresh/k{1,4}d60.bin;do
 d=exp11/$k-$(basename "$f" .bin)
 $bin/shd_train_full --model full-adaptive --hidden 1059840 --seed 1 --test "$f" --benchmark-checkpoint "$w" --benchmark-warmup 32 --out "$d" >extra-bench.log 2>&1
 echo "$d,$(tail -1 "$d"/benchmark.csv)"
 done
done
echo COMPLETE
