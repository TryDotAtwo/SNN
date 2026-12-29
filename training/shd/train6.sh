#!/usr/bin/env bash
set -eu
export PATH=/root/.cargo/bin:$PATH SNN_VALID_IDS=/root/held
until grep -q READY setup.log;do sleep 5;done
rustc -O async_recall.rs -o gen6
./gen6
set -eu
cp pristine/shd/shd_full_cuda.cu training/shd/
cp trace6.cuh training/shd/
sed -i '/^__global__ void make_current/i#include "trace6.cuh"
 /Device<uint16_t> roi_;/a\    Device<float> bind3_,state6_,grad6_;
 /const bool train_local = training \&\& mode_ == Mode::Full;/a\        bind3_.resize(readout_width);state6_.resize(shape::regions_count);grad6_.resize(shape::regions_count);
 /BLAS_CHECK(cublasSgemv(blas_.get(), CUBLAS_OP_T, readout_width, classes, \&one, readout,/i\                trace6<<<grid(shape::regions_count),threads>>>(features_.get(),state6_.get());project6<<<grid(readout_width),threads>>>(state6_.get(),bind3_.get());
 s/readout_width, features_.get(), 1, \&zero, logits_.get()/readout_width, bind3_.get(), 1, \&zero, logits_.get()/
 s/threads>>>(features_.get(), error_.get(), readout_gradient);/threads>>>(bind3_.get(), error_.get(), readout_gradient);/
 /grad_regions<><<<grid(readout_width), threads>>>(readout, error_.get(), regions_.get(), regional_error_.get(), 0);/c\                        grad6_.zero();adj6<<<grid(readout_width),threads>>>(state6_.get(),readout,error_.get(),grad6_.get());bptt6<<<grid(shape::regions_count),threads>>>(features_.get(),grad6_.get(),regional_error_.get(),regions_.get());
' training/shd/shd_full_cuda.cu

grep -n 'bptt6<<<\|trace6<<<' training/shd/shd_full_cuda.cu
head -10 base.sh |sed "s/-DSHD_STREAM_FINE/'-DSHD_STREAM_FINE -DRECALL6=$1'/" >build6
echo done >>build6
bash build6
mkdir -p out
b=(fine/shd_train_full --model full-adaptive --hidden 1059840 --seed 1)
"${b[@]}" --train data/train.bin --batch 16 --init-checkpoint fine.init --lr .0001 --epochs 8 --out out/model >training6.log 2>&1
for f in data/k*.bin;do
 d=panel/$(basename "$f" .bin)
 "${b[@]}" --test "$f" --benchmark-checkpoint out/model/weights.f32le --benchmark-warmup 32 --out "$d" >bench6.log 2>&1
 echo "$d,$(tail -1 "$d/benchmark.csv")"
done
echo COMPLETE
