set -eu
export PATH=/root/.cargo/bin:$PATH SNN_OUTPUT_CLASSES=20 SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed SNN_VALID_IDS=/root/held NVCC_PREPEND_FLAGS=-DSHD_STREAM_FINE
k=speechfull
sed '/^if \[\[ .* == inference \]\]; then$/,$d' training/shd/build_full.sh >training/shd/relink20.sh
echo 'for name in "$@";do if test "$name" != speechfull;then nvcc "${flags[@]}" -c "$source_dir/$name.cu" -o "$build/$name.o";fi;done' >>training/shd/relink20.sh
bash training/shd/relink20.sh $k full_backward full_transport >support.log 2>&1
mkdir -p pair20
cp training/shd/write8.cuh template20
cp training/shd/shd_full_cuda.cu model20.cu
for m in 3 2 1 0;do
 mkdir -p arm$m
 if test "$m" = 3;then cp out/full/weights.f32le arm$m/w;else
  until curl -fsSL https://huggingface.co/datasets/TryDotAtwo/snn-gpu-results/resolve/main/timescale/tern20-$m.tgz -o arm$m/a.tgz;do sleep 15;done
  tar xzfO arm$m/a.tgz out/full/weights.f32le >arm$m/w
  sed "1s/ARM20 3/ARM20 $m/" template20 >training/shd/write8.cuh
  bash training/shd/relink20.sh $k shd_full_cuda >arm$m/compile.log 2>&1
  nvcc -arch=sm_86 -shared $k/{shd_full_cuda,full_backward,full_transport,full_forward,full_inference,native_plan,native_relay}.o -lcublas -o $k/libshd_cuda.so
 fi
 b=($k/shd_train_full --model full-adaptive --hidden 1059840 --seed 1 --test speech/test.bin --benchmark-checkpoint arm$m/w --benchmark-warmup 32)
 "${b[@]}" --out pair20/$m >arm$m/bench.log 2>&1
 echo $m;tail -1 pair20/$m/benchmark.csv
 if test "$m" = 3;then
 SCALAR20=1 "${b[@]}" --out pair20/scalar >scalar.log 2>&1
 tail -1 pair20/scalar/benchmark.csv
 NO8=1 SCALAR20=1 "${b[@]}" --out pair20/noedges >noedges.log 2>&1
 tail -1 pair20/noedges/benchmark.csv
 fi
done
cp template20 training/shd/write8.cuh
echo DONE
