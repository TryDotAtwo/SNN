set -eu
export PATH=/root/.cargo/bin:$PATH
until grep -q COMPLETE speech11.log;do sleep 15;done
sed 's/extbench/pc11/g' buildext >buildpc11
sed '/fwrite(\&row/i\        float x[49900]; CUDA_CHECK(cudaMemcpy(x,features_.get(),sizeof x,cudaMemcpyDeviceToHost)); for(int t=0;t<50;t++)for(int b=0;b<140;b++)u[140*t+b]=x[t*998+b*998/140];' record10.cuh >rec11.cuh
sed '/encode10<<</r rec11.cuh' model10.cu >training/shd/shd_full_cuda.cu
sed 's/u+=v;a+=g;x+=.5\*v\/(1-v);/u+=min(1.f,max(0.f,2.f*v-1.f));a+=g;x+=v;/' stat10.cpp >stat11.cpp
grep -q 'x+=v;' stat11.cpp
grep -q 'float x\[49900\]' rec11.cuh
g++ -O2 stat11.cpp -o stat11
bash buildpc11
pc11/shd_train_full --model full-adaptive --hidden 1059840 --seed 1 --test speech/test.bin --benchmark-checkpoint exp11/full/weights.f32le --benchmark-warmup 32 --out diag11 >probe11.log 2>&1
./stat11 speech/test.bin |tee exp11/gate.csv
echo COMPLETE
