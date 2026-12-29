set -eu
export PATH=/root/.cargo/bin:$PATH SNN_OUTPUT_CLASSES=20 SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed SNN_VALID_IDS=/root/held NVCC_PREPEND_FLAGS=-DSHD_STREAM_FINE
grep ready boot17.log
mkdir -p panel17
k=speechfull
f=$k/region_inference_device.cuh
cp "$f" original17
sed '/^if \[\[ .* == inference \]\]; then$/,$d' training/shd/build_full.sh >training/shd/fast17.sh
cp training/shd/fast17.sh training/shd/support17.sh
echo 'compile_inference' >>training/shd/fast17.sh
echo 'for name in shd_full_cuda full_backward full_transport; do nvcc "${flags[@]}" -c "$source_dir/$name.cu" -o "$build/$name.o";done' >>training/shd/support17.sh
for d in base lag1 ema lag4; do
 if test "$d" != base;then
 if test "$d" = lag1;then bash training/shd/support17.sh $k >support.log 2>&1;fi
 case $d in
 lag1) code='const half signal17=h17[0][region]; h17[0][region]=x17;';;
 ema) code='const half signal17=__hfma(__float2half_rn(0.125f),__hsub(x17,h17[0][region]),h17[0][region]); h17[0][region]=signal17;';;
 lag4) code='const half signal17=h17[3][region]; h17[3][region]=h17[2][region]; h17[2][region]=h17[1][region]; h17[1][region]=h17[0][region]; h17[0][region]=x17;';;
 esac
 sed -e '/unsigned region_spikes\[Regions\] = {}/a half h17[4][Regions] = {};' -e "/current\[region\] = __half2half2(full_shd::apply_regional_drive/i const half x17=__low2half(current[region]); $code" -e 's/apply_regional_drive(params, __low2half(current\[region\]),/apply_regional_drive(params, signal17,/' original17 >"$f"
 grep 'apply_regional_drive(params, signal17' "$f"
 bash training/shd/fast17.sh $k >compile$d.log 2>&1
 nvcc -arch=sm_86 -shared $k/{shd_full_cuda,full_backward,full_transport,full_forward,full_inference,native_plan,native_relay}.o -lcublas -o $k/libshd_cuda.so
 fi
 $k/shd_train_full --model full-adaptive --hidden 1059840 --seed 1 --test speech/test.bin --benchmark-checkpoint src15/out/full/weights.f32le --benchmark-warmup 32 --out panel17/$d >bench$d.log 2>&1
 echo "$d";tail -1 panel17/$d/benchmark.csv
done
echo DONE
