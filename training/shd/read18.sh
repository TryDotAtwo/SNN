set -eu
export PATH=/root/.cargo/bin:$PATH SNN_OUTPUT_CLASSES=20 SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed SNN_VALID_IDS=/root/held NVCC_PREPEND_FLAGS=-DSHD_STREAM_FINE
grep ready boot18.log
mkdir -p panel18
k=speechfull
f=$k/region_inference_device.cuh
cp "$f" original18
sed '/^if \[\[ .* == inference \]\]; then$/,$d' training/shd/build_full.sh >training/shd/fast18.sh
cp training/shd/fast18.sh training/shd/support18.sh
echo 'compile_inference' >>training/shd/fast18.sh
echo 'for name in shd_full_cuda full_backward full_transport; do nvcc "${flags[@]}" -c "$source_dir/$name.cu" -o "$build/$name.o";done' >>training/shd/support18.sh
for d in base 2 4 8; do
 if test "$d" != base;then
 if test "$d" = 2;then bash training/shd/support18.sh $k >support.log 2>&1;fi
 cmp original17 original18
 sed -e '358a __half2 held18[Regions] = {};' \
 -e "394a const bool refresh18 = (tick % ${d}u) == 0; if (refresh18) {" \
 -e '402a }' -e '458i __half2 current[Regions]; if (refresh18) {' \
 -e '462d' -e '528a for(int r=0;r<Regions;++r) held18[r]=current[r]; } else { for(int r=0;r<Regions;++r) current[r]=held18[r]; }' original18 >"$f"
 grep -q 'if (refresh18)' "$f"
 bash training/shd/fast18.sh $k >compile$d.log 2>&1
 nvcc -arch=sm_86 -shared $k/{shd_full_cuda,full_backward,full_transport,full_forward,full_inference,native_plan,native_relay}.o -lcublas -o $k/libshd_cuda.so
 fi
 $k/shd_train_full --model full-adaptive --hidden 1059840 --seed 1 --test speech/test.bin --benchmark-checkpoint src15/out/full/weights.f32le --benchmark-warmup 32 --out panel18/$d >bench$d.log 2>&1
 echo "$d";tail -1 panel18/$d/benchmark.csv
done
echo DONE
