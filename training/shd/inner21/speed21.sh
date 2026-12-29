set -eu
export PATH=/root/.cargo/bin:$PATH SNN_OUTPUT_CLASSES=20 SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed NVCC_PREPEND_FLAGS=-DSHD_STREAM_FINE
sed '/^compile_inference$/,$d' training/shd/repack21.sh >training/shd/opt21.sh
cat >>training/shd/opt21.sh <<'END'
compile_inference
nvcc -arch=sm_86 -shared "$build"/{shd_cover21,full_backward,full_transport,full_forward,full_inference,native_plan,native_relay}.o -lcublas -o "$build/libshd_cuda.so"
END
for k in opt21;do
 cp -a cover21 "$k"
 f=$k/region_inference_device.cuh
 if test "$k" = opt21;then
  sed -i 's@return __floats2half2_rn(lo21.*;@return __hsub2(unpack_half2(0x3c203c20u+unsigned(lo21)+(unsigned(hi21)<<16)),unpack_half2(0x3c203c20u));@' "$f"
  grep -q 3c203c20 "$f"
 fi
 bash training/shd/opt21.sh "$k" >"$k".log 2>&1
done
echo DONE
