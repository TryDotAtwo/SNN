set -eu
cd /root
export PATH=/root/.cargo/bin:$PATH SNN_OUTPUT_CLASSES=20 SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed NVCC_PREPEND_FLAGS=-DSHD_STREAM_FINE
g++ -O3 inner22/mask.cpp -o mask
mkdir -p out22
sed '/^if \[\[ .* == inference \]\]; then$/,$d' training/shd/build_full.sh >training/shd/build22.sh
cat >>training/shd/build22.sh <<'END'
compile_inference
for name in shd22 full_backward full_transport; do
 if ! test -f "$build/$name.o";then nvcc "${flags[@]}" -c "$source_dir/$name.cu" -o "$build/$name.o";fi
done
nvcc -arch=sm_86 -shared "$build"/{shd22,full_backward,full_transport,full_forward,full_inference,native_plan,native_relay}.o -lcublas -o "$build/libshd_cuda.so"
END
sed '/if(local<3072)/a\    if(local>=4608 \&\& local<4800){int base=index-local+1024*((local-4608)/64)+32*(local%32);unsigned bits=0;for(int j=0;j<32;j++){float x=master[base+j];bits|=unsigned((local\&32)?x<0:x>0)<<j;}effective[index]=__uint_as_float(bits);return;}
' training/shd/shd_full_cuda.cu >training/shd/shd22.cu
cp -a inner21 fast22
sed -i '/^    unsigned pos21/,/^    const auto add21/{ /^    const auto add21/!d; }
 /^    const auto add21/i\    unsigned pos21[3],neg21[3];\n    _Pragma("unroll") for(int h=0;h<3;h++){pos21[h]=__float_as_uint(slab[4608+64*h+lane]); neg21[h]=__float_as_uint(slab[4640+64*h+lane]);}
 s/int lo21=.*/int lo21=__popc((l21^neg21[f21])\&(pos21[f21]|neg21[f21]))-__popc(neg21[f21]);/
 s/int hi21=.*/int hi21=__popc((h21^neg21[f21])\&(pos21[f21]|neg21[f21]))-__popc(neg21[f21]);/
 s@return __floats2half2_rn(lo21.*;@return __hsub2(unpack_half2(0x3c203c20u+unsigned(lo21)+(unsigned(hi21)<<16)),unpack_half2(0x3c203c20u));@
' fast22/region_inference_device.cuh
bash training/shd/build22.sh fast22 >fast22.log 2>&1
cp -a fast22 high22
sed -i 's/3c203c20/44204420/g' high22/region_inference_device.cuh
bash training/shd/build22.sh high22 >high22.log 2>&1
bash inner22/run.sh
