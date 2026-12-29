set -eu
export PATH=/root/.cargo/bin:$PATH SNN_OUTPUT_CLASSES=20 SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed NVCC_PREPEND_FLAGS=-DSHD_STREAM_FINE
cp -a packed21 cover21
sed -i '/lo21\*.*hi21/s/1.f\/256/1.f\/1024/g' cover21/region_inference_device.cuh
cp inner21/region_training_device.cuh cover21/
sed -i '/lo21\*.*hi21/s/1.f\/256/1.f\/1024/g' cover21/region_training_device.cuh
cat >cover.cuh <<'CCC'
    if(local<3072){
        int j=index%32, row=(local/32)%32;
        unsigned score=j==row?0u:__float_as_uint(fabsf(value));
        unsigned peak=__reduce_max_sync(0xffffffffu,score);
        unsigned best=__ballot_sync(0xffffffffu,score==peak && j!=row);
        int source=peak?__ffs(best)-1:(row+1)%32;
        bool on=fabsf(value)>=1.f/2048 || j==source;
        effective[index]=on?copysignf(1.f/1024,value):0.f;
        unsigned p=__ballot_sync(0xffffffffu,on && !signbit(value));
        unsigned n=__ballot_sync(0xffffffffu,on && signbit(value));
        if(!j){
           int off=index-local+4608+(local/1024)*64+row;
           effective[off]=__uint_as_float(p);
           effective[off+32]=__uint_as_float(n);
        }
        return;
    }
    if(local>=4608 && local<4800)return;
CCC
sed '/if(local<3072)/r cover.cuh
 /if(local<3072)/d' training/shd/shd_full_cuda.cu >training/shd/shd_cover21.cu
sed 's/shd_packed21/shd_cover21/g;/^compile_inference$/a nvcc "${flags[@]}" -UHYBRID_REGION_TICK_UNROLL -DHYBRID_REGION_TICK_UNROLL=1 -c "$source_dir/full_forward.cu" -o "$build/full_forward.o"' training/shd/repack21.sh >training/shd/cover21.sh
bash training/shd/cover21.sh cover21 >coverbuild.log 2>&1
sed 's/inner21/cover21/g;s/out21/outcover/g;s/bench21/benchcover/g;s/train21.log/traincover.log/g;s/^"\${b\[@\]}" --test/SNN_REPORT_SPIKES=1 "${b[@]}" --test/' train21 >traincover
bash traincover
echo COVERDONE
