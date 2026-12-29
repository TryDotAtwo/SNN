set -eu
export PATH=/root/.cargo/bin:$PATH
until grep -q COMPLETE job11.log;do sleep 12;done
for k in oldclip newsmooth;do
 if test $k = oldclip;then bin=clipbin;w=out/full;else bin=fine;w=exp11/full;fi
 for f in fresh/k4d60.bin fresh/k1d4.bin;do
 d=exp11/$k-$(basename "$f" .bin)
 $bin/shd_train_full --model full-adaptive --hidden 1059840 --seed 1 --test "$f" --benchmark-checkpoint $w/weights.f32le --benchmark-warmup 32 --out "$d" >bench11.log 2>&1
 echo "$d,$(tail -1 "$d"/benchmark.csv)"
 done
done
sed 's/extbench/probeclip/g' buildext >buildpc
sed '/encode10<<</r record10.cuh' model10.cu >training/shd/shd_full_cuda.cu
bash buildpc
sed 's/x+=.5\*v\/(1-v);/x+=0;/;s/bin,n,x,u/bin,n,unused,u/' stat10.cpp >stat11.cpp
g++ -O2 stat11.cpp -o stat11
for k in oldclip newclip; do
 if test $k = oldclip;then w=out/full;else w=exp11/full;fi
 probeclip/shd_train_full --model full-adaptive --hidden 1059840 --seed 1 --test fresh/k4d60.bin --benchmark-checkpoint $w/weights.f32le --benchmark-warmup 32 --out diag11/$k >probe11.log 2>&1
 ./stat11 fresh/k4d60.bin >exp11/$k.csv
done
echo COMPLETE
