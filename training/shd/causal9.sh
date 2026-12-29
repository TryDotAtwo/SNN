set -eu
export PATH=/root/.cargo/bin:$PATH
until grep -q BUILT job9.log;do sleep 4;done
f=training/shd/shd_full_cuda.cu
sed -i '
 /if(mode8!=1){/,/constexpr float one/ s/set.frames.get(), row,/set.frames.get(), std::getenv("CORE9")?(row+1137)%set.samples:row,/
 /encode8<<</s/set.frames.get(),row,/set.frames.get(),std::getenv("GATE9")?(row+1137)%set.samples:row,/
 /loss<<<1, 1>>>(logits_.get(), readout + readout_width \* classes, set.labels.get(), row, error_/i\                if(std::getenv("DUMP9")){static FILE* fp=fopen(std::getenv("DUMP9"),"wb");float z[classes],b[classes];CUDA_CHECK(cudaMemcpy(z,logits_.get(),sizeof z,cudaMemcpyDeviceToHost));CUDA_CHECK(cudaMemcpy(b,readout+readout_width*classes,sizeof b,cudaMemcpyDeviceToHost));for(int j=0;j<classes;j++)z[j]+=b[j];fwrite(\&row,4,1,fp);fwrite(z,4,classes,fp);}
 /validate_parameters(r + 3\*n, r + 4\*n/s/0.125f/0.f/
' $f
grep -nE 'CORE9|GATE9|DUMP9|incoming gain' $f
bash buildspeech >compile9.log 2>&1
mkdir -p panel
g++ -O2 -std=c++17 cut9.cpp -o cut9
./cut9
for k in full far tensor cuda local all core gate both raw; do
 unset RAW8 CORE9 GATE9
 w=orig/out/full/weights.f32le
 case $k in
 raw) export RAW8=1;w=orig/out/raw/weights.f32le;;
 core) export CORE9=1;;
 gate) export GATE9=1;;
 both) export CORE9=1 GATE9=1;;
 full) ;;
 *) w=$k.f32le;;
 esac
 DUMP9=panel/$k.bin speechfull/shd_train_full --model full-adaptive --hidden 1059840 --seed 1 --test speech/test.bin --benchmark-checkpoint $w --benchmark-warmup 32 --out panel/$k >panel/$k.log 2>&1
 echo $k
done
echo COMPLETE
