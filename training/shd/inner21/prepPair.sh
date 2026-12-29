set -eu
export PATH=/root/.cargo/bin:$PATH SNN_OUTPUT_CLASSES=20 SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed NVCC_PREPEND_FLAGS=-DSHD_STREAM_FINE
url=https://huggingface.co/datasets/TryDotAtwo/snn-gpu-results/resolve/main/timescale
curl -fsSL --retry 6 "$url/tern20-0.tgz"|tar xzO out/full/weights.f32le >ctrl21.f32le
cp -a inner21 fp21
sed '1s/TERN21 1/TERN21 0/' training/shd/shd_full_cuda.cu >training/shd/shd_fp21.cu
cat >float21.cuh <<'F21'
    const auto add21=[&](unsigned f21,unsigned pair21){
        unsigned lo=__ballot_sync(0xffffffffu,(pair21&65535u)!=0);
        unsigned hi=__ballot_sync(0xffffffffu,(pair21>>16)!=0);
        float a21=0,b21=0;
        const float* w21=slab+f21*1024+lane*32;
        #pragma unroll 1
        for(unsigned active=lo|hi;active;active&=active-1){
            int j21=__ffs(active)-1;
            float v=w21[j21];
            if((lo>>j21)&1u)a21+=v;
            if((hi>>j21)&1u)b21+=v;
        }
        return __floats2half2_rn(a21,b21);
    };
F21
for f in fp21/region_{training,inference}_device.cuh;do
 sed -i '/\/\/ 3 banks of 32/r float21.cuh
 /\/\/ 3 banks of 32/,/^    };/d' "$f"
 grep -q '__ffs(active)' "$f"
done
sed '/^if \[\[ .* == inference \]\]; then$/,$d' training/shd/build_full.sh >training/shd/relink21.sh
cat >>training/shd/relink21.sh <<'END'
compile_inference
for name in shd_fp21 full_backward full_transport;do nvcc "${flags[@]}" -c "$source_dir/$name.cu" -o "$build/$name.o";done
nvcc -arch=sm_86 -shared "$build"/{shd_fp21,full_backward,full_transport,full_forward,full_inference,native_plan,native_relay}.o -lcublas -o "$build/libshd_cuda.so"
END
bash training/shd/relink21.sh fp21 >relink21.log 2>&1
echo DONE
