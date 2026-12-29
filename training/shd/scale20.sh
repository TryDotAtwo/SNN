set -eu
export PATH=/root/.cargo/bin:$PATH SNN_OUTPUT_CLASSES=20 SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed SNN_VALID_IDS=/root/held NVCC_PREPEND_FLAGS=-DSHD_STREAM_FINE
k=speechfull
unset SNN_VALID_IDS
cp training/shd/tern20.cuh old20
sed 's@1.f/512@1.f/64@g;s/0.25f\*sum/2.f*sum/' old20 >training/shd/tern20.cuh
sed 's/0.25f\*tr20/2.f*tr20/g' template20 >training/shd/write8.cuh
cp model20.cu training/shd/shd_full_cuda.cu
bash training/shd/relink20.sh $k shd_full_cuda >scalecompile.log 2>&1
nvcc -arch=sm_86 -shared $k/{shd_full_cuda,full_backward,full_transport,full_forward,full_inference,native_plan,native_relay}.o -lcublas -o $k/libshd_cuda.so
b=($k/shd_train_full --model full-adaptive --hidden 1059840 --seed 1)
"${b[@]}" --train speech/train.bin --batch 16 --epochs 2 --lr .0001 --init-checkpoint src15/out/full/weights.f32le --out out/scale >scaletrain.log 2>&1
"${b[@]}" --test speech/test.bin --benchmark-checkpoint out/scale/weights.f32le --benchmark-warmup 32 --out panelScale >scaletest.log 2>&1
sed 's/\.125f/1.f/g' edges20.cpp >edgesScale.cpp
g++ -O3 edgesScale.cpp -o scaled
./scaled 3412086 src15/out/full/weights.f32le out/scale/weights.f32le >edgesScale.txt
tar czf scale20.tgz scale20 training/shd/{tern20.cuh,write8.cuh} edgesScale.cpp edgesScale.txt scaletrain.log scaletest.log out/scale panelScale
stat -c%s scale20.tgz;sha256sum scale20.tgz
cat edgesScale.txt;tail -4 out/scale/epochs.csv;tail -1 panelScale/benchmark.csv
echo DONE
