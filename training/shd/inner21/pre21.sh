set -eu
export PATH=/root/.cargo/bin:$PATH SNN_OUTPUT_CLASSES=20 SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed NVCC_PREPEND_FLAGS=-DSHD_STREAM_FINE
cp -a fp21 packed21
cp inner21/region_inference_device.cuh packed21/
sed -i '/^    unsigned pos21/,/^    const auto add21/{ /^    const auto add21/!d; }
 /^    const auto add21/i\    unsigned pos21[3],neg21[3];\n    _Pragma("unroll") for(int h=0;h<3;h++){pos21[h]=__float_as_uint(slab[4608+64*h+lane]); neg21[h]=__float_as_uint(slab[4640+64*h+lane]);}
' packed21/region_inference_device.cuh
sed '/if(local<3072)/a\    if(local>=4608 \&\& local<4800){int base=index-local+1024*((local-4608)/64)+32*(local%32);unsigned bits=0;for(int j=0;j<32;j++){float x=master[base+j];bits|=unsigned((local\&32)?x<=-1.f/512:x>=1.f/512)<<j;}effective[index]=__uint_as_float(bits);return;}
' training/shd/shd_full_cuda.cu >training/shd/shd_packed21.cu
sed 's/shd_fp21/shd_packed21/g;s/ full_backward full_transport;/;/' training/shd/relink21.sh >training/shd/repack21.sh
bash training/shd/repack21.sh packed21 >repack21.log 2>&1
echo DONE
