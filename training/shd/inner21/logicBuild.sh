set -eu
export PATH=/root/.cargo/bin:$PATH SNN_OUTPUT_CLASSES=20 SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed NVCC_PREPEND_FLAGS=-DSHD_STREAM_FINE
cp -a opt21 logic21
sed -i 's/int lo21=.*/int lo21=__popc((l21^neg21[f21])\&(pos21[f21]|neg21[f21]))-__popc(neg21[f21]);/;s/int hi21=.*/int hi21=__popc((h21^neg21[f21])\&(pos21[f21]|neg21[f21]))-__popc(neg21[f21]);/' logic21/region_inference_device.cuh
bash training/shd/opt21.sh logic21 >logic21.log 2>&1
echo DONE
