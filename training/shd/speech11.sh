set -eu
export PATH=/root/.cargo/bin:$PATH
until grep -q COMPLETE probe10.log;do sleep 12;done
cat orig/write8.cuh core11.cuh >training/shd/write8.cuh
cp model10.cu training/shd/shd_full_cuda.cu
sed 's/extbench/clipbin/g' buildext >build11
bash build11
mkdir -p exp11/full
clipbin/shd_train_full --model full-adaptive --hidden 1059840 --seed 1 --train speech/train.bin --batch 16 --lr .0001 --epochs 8 --out exp11/full >train11.log 2>&1
for k in new old newoff oldclip newsmooth;do
 unset NO8
 case $k in
 new) bin=clipbin;w=exp11/full;;
 old) bin=speechfull;w=out/full;;
 newoff) bin=clipbin;w=exp11/full;export NO8=1;;
 oldclip) bin=clipbin;w=out/full;;
 newsmooth) bin=speechfull;w=exp11/full;;
 esac
 SNN_REPORT_SPIKES=1 $bin/shd_train_full --model full-adaptive --hidden 1059840 --seed 1 --test speech/test.bin --benchmark-checkpoint "$w"/weights.f32le --benchmark-warmup 32 --out exp11/$k >bench11.log 2>&1
 echo "$k,$(tail -1 exp11/$k/benchmark.csv)"
done
unset NO8
sed 's/out\/full/exp11\/full/g' mask10.cpp >mask11.cpp
g++ -O2 mask11.cpp -o mask11
./mask11 20
for k in aligned rest linear products nocuda notensor nolocal;do
 clipbin/shd_train_full --model full-adaptive --hidden 1059840 --seed 1 --test speech/test.bin --benchmark-checkpoint "$k.f32le" --benchmark-warmup 32 --out exp11/$k >bench11.log 2>&1
 echo "$k,$(tail -1 exp11/$k/benchmark.csv)"
done
echo COMPLETE
