set -eu
export PATH=/root/.cargo/bin:$PATH SNN_OUTPUT_CLASSES=20 SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed NVCC_PREPEND_FLAGS=-DSHD_STREAM_FINE
cp -a fp21 cache21
cat >cachewarm <<'F'
    static_assert(shared_parameter_words>=48*block_threads);
    for(int j=0;j<48;j++){
        const float *p=slab+(j/16)*1024+32*lane+2*(j%16);
        shared[j*block_threads+threadIdx.x]=pack_half2(__floats2half2_rn(p[0],p[1]));
    }
F
sed -i '/for (unsigned tick = 0; tick < ticks; ++tick)/e cat cachewarm
 s@float v=w21\[j21\];@const unsigned u=shared[(16*f21+(j21>>1))*block_threads+threadIdx.x]; float v=__half2float(__ushort_as_half(unsigned short_PLACE((u>>(16*(j21\&1)))\&65535u)));@
 s/unsigned short_PLACE/static_cast<unsigned short>/
' cache21/region_inference_device.cuh
grep -q 'j<48' cache21/region_inference_device.cuh
sed 's/shd_cover21/shd_fp21/g' training/shd/opt21.sh >training/shd/cache21.sh
bash training/shd/cache21.sh cache21 >cachebuild.log 2>&1
echo READY
run21(){
 SNN_REPORT_SPIKES=1 "$1"/shd_train_full --model full-adaptive --hidden 1059840 --seed 1 --test speech/test.bin --benchmark-checkpoint "$2" --benchmark-warmup 32 --out "pair21/$3" >"$3-pair.log" 2>&1
 echo "$3";grep -m1 RESOURCE "$3-pair.log";tail -1 "pair21/$3/benchmark.csv";tail -1 "pair21/$3/activity.csv"
}

run21 cache21 float21.f32le cache
echo DONE
