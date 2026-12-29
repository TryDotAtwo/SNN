set -eu
cd /root
sed '/^run high22/,$d' inner22/run.sh >more
. ./more
for r in 1 2;do
 mkdir -p trial$r
 sed "s@out22@trial$r@g" more >trial
 . ./trial
 for k in 8 7 6 5 0;do run fast22 dense $k;done
 run high22 sparse -2
done
sed -i 's/3c203c20/44204420/g' audit22/region_inference_device.cuh
export PATH=/root/.cargo/bin:$PATH SNN_OUTPUT_CLASSES=20 SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed NVCC_PREPEND_FLAGS=-DSHD_STREAM_FINE
bash training/shd/audit22.sh audit22 >audit-high.log 2>&1
k=-2
./mask sparse $k masked >/dev/null
SNN_REPORT_SPIKES=1 audit22/shd_train_full --model full-adaptive --hidden 1059840 --seed 1 --test speech/test.bin --benchmark-checkpoint masked --benchmark-warmup 32 --out audit/$k >audit/$k.log 2>&1
./usage $k >>usage.log
tar czf inner22.tgz inner22 out22 trial1 trial2 audit usage.log training/shd/{build22.sh,shd22.cu,audit22.cu} fast22/region_inference_device.cuh
stat -c%s inner22.tgz
sha256sum inner22.tgz
