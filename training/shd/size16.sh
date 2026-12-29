set -eu
export PATH=/root/.cargo/bin:$PATH SNN_OUTPUT_CLASSES=20 SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed SNN_VALID_IDS=/root/held NVCC_PREPEND_FLAGS=-DSHD_STREAM_FINE
grep ready boot16.log
mkdir -p panel16
cp speechfull/region_inference_device.cuh original16
for d in 1 2 4 0;do
 k=speechfull
 if test $d != 1;then
 f=$k/region_inference_device.cuh
 cp original16 "$f"
 case $d in
 2) cond='p == 0';;
 4) cond='p == 0 && offset % 2 == 0';;
 0) cond='false';sed -i 's/region_spikes\[region\] += fired \& 0x00010001u;/region_spikes[region] += 5u * (fired \& 0x00010001u);/' "$f";;
 esac
 sed -i "/const auto tile_values = joint_modules.tensor(tile);/,/if constexpr (fuse_cuda_pairs \&\& epilogue == 2)/{ /for (int p = 0; p < 2; ++p) {/a if (!($cond)) continue;
 s/+= (spikes\[tile\].b\[p\] \& 0x04000400u) >> 10;/+= ${d}u * ((spikes[tile].b[p] \& 0x04000400u) >> 10);/
 }" "$f"
 grep -F "if (!($cond))" "$f"
 cp "$f" variant$d.cuh
 sed '/^if \[\[ .* == inference \]\]; then$/,$d' training/shd/build_full.sh >training/shd/fast16.sh
 echo 'compile_inference' >>training/shd/fast16.sh
 bash training/shd/fast16.sh $k >compile$d.log 2>&1
 if test $d = 2;then
 sed '/^compile_inference$/d' training/shd/fast16.sh >training/shd/support16.sh
 echo 'for name in shd_full_cuda full_backward full_transport; do nvcc "${flags[@]}" -c "$source_dir/$name.cu" -o "$build/$name.o";done' >>training/shd/support16.sh
 bash training/shd/support16.sh $k >support.log 2>&1
 fi
 nvcc -arch=sm_86 -shared $k/{shd_full_cuda,full_backward,full_transport,full_forward,full_inference,native_plan,native_relay}.o -lcublas -o $k/libshd_cuda.so
 fi
 $k/shd_train_full --model full-adaptive --hidden 1059840 --seed 1 --test speech/test.bin --benchmark-checkpoint src15/out/full/weights.f32le --benchmark-warmup 32 --out panel16/d$d >bench$d.log 2>&1
 cat panel16/d$d/benchmark.csv
done
echo DONE
