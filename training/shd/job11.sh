set -eu
export PATH=/root/.cargo/bin:$PATH SNN_VALID_IDS=/root/held
mkdir -p exp11
sed 's/u\[i\]=v\/(v+.5f);/u[i]=fminf(1.f,fmaxf(0.f,2.f*(v-.5f)));/;s/float h=1.f-u\[i\];/float h=(u[i]>0.f \&\& u[i]<1.f)?1.f:0.f;/' core10.cuh >core11.cuh
cat orig/write8.cuh core11.cuh >training/shd/write8.cuh
cp model10.cu training/shd/shd_full_cuda.cu
sed 's/extbench/clipbin/g' buildext >build11
bash build11
sed 's/800 + k as u64/12000 + k as u64/;s/"data"/"fresh"/g;s|"data/|"fresh/|g' async_recall.rs >fresh.rs
rustc -O fresh.rs -o gen11; ./gen11
b=(clipbin/shd_train_full --model full-adaptive --hidden 1059840 --seed 1)
mkdir -p exp11/full
find data -name 'train.bin'
"${b[@]}" --train data/train.bin --batch 16 --init-checkpoint fine.init --lr .0001 --epochs 8 --out exp11/full >train11.log 2>&1
for f in fresh/k*.bin;do
 for k in old new;do
 if test $k = old;then bin=fine;w=out/full;else bin=clipbin;w=exp11/full;fi
 d=exp11/$k-$(basename "$f" .bin)
 $bin/shd_train_full --model full-adaptive --hidden 1059840 --seed 1 --test "$f" --benchmark-checkpoint $w/weights.f32le --benchmark-warmup 32 --out "$d" >bench11.log 2>&1
 echo "$d,$(tail -1 "$d"/benchmark.csv)"
 done
done
echo COMPLETE
