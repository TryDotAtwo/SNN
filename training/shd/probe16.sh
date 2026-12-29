set -eu
export PATH=/root/.cargo/bin:$PATH SNN_OUTPUT_CLASSES=20 SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed SNN_VALID_IDS=/root/held NVCC_PREPEND_FLAGS=-DSHD_STREAM_FINE
grep ready boot16.log
mkdir -p panel16

for d in 1 4;do
 k=speechfull
 f=speechfull/region_inference_device.cuh
 if test $d = 1;then cp original16 "$f";else cp variant4.cuh "$f";fi
 sed -i 's/apply_regional_drive(params, __low2half(current\[region\]),/apply_regional_drive(params, __float2half_rn(0.f),/' "$f"
 grep 'apply_regional_drive(params, __float2half_rn' "$f"
 bash training/shd/fast16.sh $k >cutcompile$d.log 2>&1
 nvcc -arch=sm_86 -shared $k/{shd_full_cuda,full_backward,full_transport,full_forward,full_inference,native_plan,native_relay}.o -lcublas -o $k/libshd_cuda.so
 $k/shd_train_full --model full-adaptive --hidden 1059840 --seed 1 --test speech/test.bin --benchmark-checkpoint src15/out/full/weights.f32le --benchmark-warmup 32 --out panel16/cut$d >cutbench$d.log 2>&1
 cat panel16/cut$d/benchmark.csv
done
echo DONE
