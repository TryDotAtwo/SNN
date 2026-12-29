#!/usr/bin/env bash
set -eu
export PATH=/root/.cargo/bin:$PATH SNN_VALID_IDS=/root/held
until grep -q READY setup.log;do sleep 5;done
rustc -O async_recall.rs -o gen6
./gen6
set -eu
cp pristine/shd/shd_full_cuda.cu training/shd/
cp write8.cuh training/shd/
sed -i '/^__global__ void make_current/i#include "write8.cuh"
 /const bool train_local = training \&\& mode_ == Mode::Full;/i\        const int mode8 = std::getenv("RAW8")?1:(std::getenv("NO8")?2:0);
 /Device<uint16_t> roi_;/a\    Device<float> bind3_,state6_,grad6_,u8_,a8_,d8_;
 /const bool train_local = training \&\& mode_ == Mode::Full;/a\        bind3_.resize(readout_width);state6_.resize(shape::regions_count);grad6_.resize(shape::regions_count);u8_.resize(7000);a8_.resize(7000);d8_.resize(7000);
 /const bool train_local = training/,/if (++pending == batch_/ {
 /BLAS_CHECK(cublasSgemv(blas_.get(), CUBLAS_OP_T, readout_width, classes, \&one, readout,/i\                encode8<<<grid(7000),threads>>>(set.frames.get(),row,u8_.get());gate8<<<50,160>>>(u8_.get(),readout,a8_.get(),mode8);trace8<<<grid(shape::regions_count),threads>>>(features_.get(),u8_.get(),a8_.get(),state6_.get(),training?d8_.get():nullptr,mode8);project6<<<grid(readout_width),threads>>>(state6_.get(),bind3_.get());
 s/readout_width, features_.get(), 1, \&zero, logits_.get()/readout_width, bind3_.get(), 1, \&zero, logits_.get()/
 s/threads>>>(features_.get(), error_.get(), readout_gradient);/threads>>>(bind3_.get(), error_.get(), readout_gradient);/
 /grad_regions<><<<grid(readout_width), threads>>>(readout, error_.get(), regions_.get(), regional_error_.get(), 0);/c\                        grad6_.zero();adj6<<<grid(readout_width),threads>>>(state6_.get(),readout,error_.get(),grad6_.get());back8<<<grid(shape::regions_count),threads>>>(a8_.get(),d8_.get(),grad6_.get(),regional_error_.get(),regions_.get(),mode8);if(mode8!=2)weight8<<<grid(19600),threads>>>(u8_.get(),d8_.get(),readout_gradient);

 }
' training/shd/shd_full_cuda.cu

sed -i '/if (updated == 0) throw .*training made no recurrent/s/updated == 0/mode8 != 1 \&\& updated == 0/
 /const int mode8 =/,/if (++pending == batch_/ {
 /^                make_current<<</i\                if(mode8!=1){
 /^                constexpr float one/i\                }
 /^                        if (regional_) {$/s/if (regional_)/if(mode8==1){}else if (regional_)/
}' training/shd/shd_full_cuda.cu
grep -n 'back8<<<\|trace8<<<' training/shd/shd_full_cuda.cu
head -10 base.sh >build8
echo done >>build8
bash build8
mkdir -p out
b=(fine/shd_train_full --model full-adaptive --hidden 1059840 --seed 1)
for k in raw full;do
 unset RAW8 NO8
 if test $k = raw;then export RAW8=1;fi
 "${b[@]}" --train data/train.bin --batch 16 --init-checkpoint fine.init --lr .0001 --epochs 8 --out out/$k >$k-train.log 2>&1
 for f in data/k*.bin;do
 d=panel/$k-$(basename "$f" .bin)
 "${b[@]}" --test "$f" --benchmark-checkpoint out/$k/weights.f32le --benchmark-warmup 32 --out "$d" >bench8.log 2>&1
 echo "$d,$(tail -1 "$d/benchmark.csv")"
 done
done
for f in data/k{1,4}d{4,60}.bin;do
 d=panel/disabled-$(basename "$f" .bin)
 NO8=1 "${b[@]}" --test "$f" --benchmark-checkpoint out/full/weights.f32le --benchmark-warmup 32 --out "$d" >bench8.log 2>&1
 echo "$d,$(tail -1 "$d/benchmark.csv")"
done
echo COMPLETE
