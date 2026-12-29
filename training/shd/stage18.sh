set -eu
export PATH=/root/.cargo/bin:$PATH SNN_OUTPUT_CLASSES=20 SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed SNN_VALID_IDS=/root/held NVCC_PREPEND_FLAGS=-DSHD_STREAM_FINE
grep ready boot18.log
mkdir -p panel18
k=speechfull
f=$k/region_inference_device.cuh
cp original18 "$f"
bash training/shd/fast18.sh $k >stagecompile.log 2>&1
src=training/shd/shd_full_cuda.cu
cp "$src" backup18
sed -i '
1669i static cudaEvent_t ev18[7]; static double sum18[6]={}; static int seen18=0; if(!seen18)for(auto \&e:ev18) CUDA_CHECK(cudaEventCreate(\&e)); const bool sample18=seen18>=32 \&\& seen18<288; ++seen18; if(sample18) CUDA_CHECK(cudaEventRecord(ev18[0]));
1675i if(sample18) CUDA_CHECK(cudaEventRecord(ev18[1]));
1679i if(sample18) CUDA_CHECK(cudaEventRecord(ev18[2]));
1696i if(sample18) CUDA_CHECK(cudaEventRecord(ev18[3]));
1697i if(sample18) CUDA_CHECK(cudaEventRecord(ev18[4]));
1699i if(sample18) CUDA_CHECK(cudaEventRecord(ev18[5]));
1700i if(sample18){CUDA_CHECK(cudaEventRecord(ev18[6])); CUDA_CHECK(cudaEventSynchronize(ev18[6])); for(int j=0;j<6;++j){float ms; CUDA_CHECK(cudaEventElapsedTime(\&ms,ev18[j],ev18[j+1]));sum18[j]+=ms*1000.;if(seen18==288) fprintf(stderr,"STAGE18 %d %.4f\\n",j,sum18[j]/256.);}}
' "$src"
sed 's/for name in shd_full_cuda full_backward full_transport/for name in shd_full_cuda/' training/shd/support18.sh >training/shd/stage18.sh
bash training/shd/stage18.sh $k >stageobj.log 2>&1
cp backup18 "$src"
d=stage
 nvcc -arch=sm_86 -shared $k/{shd_full_cuda,full_backward,full_transport,full_forward,full_inference,native_plan,native_relay}.o -lcublas -o $k/libshd_cuda.so
 $k/shd_train_full --model full-adaptive --hidden 1059840 --seed 1 --test speech/test.bin --benchmark-checkpoint src15/out/full/weights.f32le --benchmark-warmup 32 --out panel18/$d >bench$d.log 2>&1
 echo "$d";tail -1 panel18/$d/benchmark.csv
echo DONE
grep STAGE18 benchstage.log
