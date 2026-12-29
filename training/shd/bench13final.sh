set -eu
export PATH=/root/.cargo/bin:$PATH
f=training/shd/shd_full_cuda.cu
test -f dump13.cu || cp $f dump13.cu
cp dump13.cu $f
sed -i '/if(prediction && count>100){/,/^}/d
/encode10<<</i\                const int head13=std::getenv("AVG13")?1:(std::getenv("LAST13")?2:(std::getenv("MIX13")?3:0)); if(head13==1)mean13<<<grid(998),threads>>>(features_.get(),state6_.get());else{
/encode10<<</s/;project6<<</;if(!head13)project6<<</
/encode10<<</a\                }
1,2500{ 
/BLAS_CHECK(cublasSgemv(blas_.get(), CUBLAS_OP_T, readout_width, classes, &one, readout,/i\                if(head13==3)mix13<<<grid(998),threads>>>(features_.get(),state6_.get());if(head13) { BLAS_CHECK(cublasSgemv(blas_.get(),CUBLAS_OP_T,998,classes,\&one,readout,998,state6_.get(),1,\&zero,logits_.get(),1)); }else
}
' $f
sed -i '/^\/\/ Frozen head replay/,$d' training/shd/write8.cuh
cat head13.cuh >>training/shd/write8.cuh
g++ -O3 mix13.cpp -llapacke -lopenblas -o mix13;OPENBLAS_NUM_THREADS=4 ./mix13 >mix13.csv
grep -n 'head13' $f
sed 's/speechfull/fast13/g' buildspeech >build13
bash build13
g++ -O2 deploy13.cpp -o deploy13
for m in shared regional;do
 ./deploy13 $m x998 z998 z140 blend
 for h in original x998 z998 z140 blend;do
 unset AVG13 LAST13 MIX13
 case $h in
 original) w=$m;;
 x998) w=$m-$h;export AVG13=1;;
 blend) w=$m-$h;export MIX13=1;;
 z998|z140) w=$m-$h;export LAST13=1;;
 esac
 d=cmp13/$m-$h
 fast13/shd_train_full --model full-adaptive --hidden 1059840 --seed 1 --test speech/test.bin --benchmark-checkpoint $w.f32le --benchmark-warmup 32 --out $d >latest13.log 2>&1
 echo "$d,$(tail -1 $d/benchmark.csv)"
 done
done
echo COMPLETE
