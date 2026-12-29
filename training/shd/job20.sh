set -eu
unset SNN_VALID_IDS
export PATH=/root/.cargo/bin:$PATH
until grep -qs ready boot20.log;do sleep 3;done
f=training/shd/shd_full_cuda.cu
p=training/shd/write8.cuh
if ! test -f training/shd/tern20.cuh;then
    cp "$(dirname "$0")/tern20.cuh" training/shd/tern20.cuh
fi
cp "$f" before20.cu
cp "$p" before20.cuh
echo "#define ARM20 $1" >"$p"
sed '/^__global__ void gate8/i #include "tern20.cuh"
s/64.f\*w\[G8+j\*C8+b\]/((ARM20\&1)?0.25f*tr20(w[G8+j*C8+b]):64.f*w[G8+j*C8+b])/g
/^    u\[i\]=fminf(1.f,fmaxf(0.f,2.f\*/a\    if(ARM20\&2){u[i+7000]=u[i];u[i]=float(u[i]>=0.5f);}
s/float h=(u\[i\]>0.f \&\& u\[i\]<1.f)/float y20=u[i+((ARM20\&2)?7000:0)]; float h=(y20>0.f \&\& y20<1.f)/
' before20.cuh >>"$p"
sed -i '
 /void upload_native_masters(const float\* values, size_t count) {/a\        packed20_=false;
s/u8_\.resize(7000)/u8_.resize(14000)/
 /Device<float> bind3_/a\    Device<uint2> masks20_; bool packed20_=false;
 /encode10<<</s/;gate8<<</;if(training)packed20_=false; if(ARM20==3 \&\& prediction \&\& !std::getenv("SCALAR20")){if(!packed20_){masks20_.resize(700);pack20<<<grid(700),threads>>>(readout,masks20_.get());packed20_=true;}pop20<<<50,160>>>(u8_.get(),masks20_.get(),a8_.get());}else gate8<<</
' "$f"
grep -q 'pop20<<<' "$f"
grep -q y20 "$p"
grep -q 'u\[i+7000\]' "$p"
test "$(grep -c 'tr20(' "$p")" = 2
bash buildspeech
b=(speechfull/shd_train_full --model full-adaptive --hidden 1059840 --seed 1)
"${b[@]}" --train speech/train.bin --batch 16 --epochs 2 --lr .0001 --init-checkpoint src15/out/full/weights.f32le --out out/full >train20.log 2>&1
"${b[@]}" --test speech/test.bin --benchmark-checkpoint out/full/weights.f32le --benchmark-warmup 32 --out panel20 >test20.log 2>&1
tail -1 panel20/benchmark.csv
echo DONE
