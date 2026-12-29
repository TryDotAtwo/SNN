set -eu
export PATH=/root/.cargo/bin:$PATH
curl -fsSL --retry 6 https://huggingface.co/datasets/TryDotAtwo/snn-gpu-results/resolve/main/timescale/write8-speech.tgz -o w8.tgz
mkdir orig; tar xzf w8.tgz -C orig
cp orig/{fetch6,train8.sh,async_recall.rs,speech8.sh,write8.cuh} .
bash fetch6 >setup.log 2>&1
cat core10.cuh >>write8.cuh
sed -i 's/encode8<<<grid(7000),threads>>>(set.frames.get(),row,/encode10<<<grid(7000),threads>>>(features_.get(),/;s/;if(mode8!=2)weight8/;route10<<<grid(7000),threads>>>(u8_.get(),readout,d8_.get(),regional_error_.get(),regions_.get(),mode8);if(mode8!=2)weight8/;s/for k in raw full;/for k in full;/' train8.sh speech8.sh
sed -i 's/encode10<<<grid(7000),threads>>>(features_.get(),u8_.get());/encode10<<<grid(7000),threads>>>(features_.get(),u8_.get(),readout+Q12,training \&\& step_==0 \&\& i==0);if(training)calibrate12<<<1,160>>>(features_.get(),set.frames.get(),row,weights_.get()+shape::parameters+Q12,std::getenv("LOCAL12")!=nullptr,step_==0 \&\& i==0);/' train8.sh
sed -i '/^bash patch8/a bash patch14' speech8.sh
sed '/^bash buildspeech/,$d' speech8.sh >prep14
bash prep14
tail -n +$(grep -n '^bash buildspeech' speech8.sh|cut -d: -f1) speech8.sh >go14
echo READY14
if test "$1" = 1;then bash go14;fi
