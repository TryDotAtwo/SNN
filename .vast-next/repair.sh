set -euo pipefail
cd /root/react
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export SHD_CUDA_ARCH=sm_89 SHD_INFERENCE_SCHEDULE=compact SHD_ROUTE_SCALE=64
export SHD_CUBE_PATH=1 SHD_CUBE_COUNTS=1 SHD_CUBE_PACKED_CARRY=1 SHD_CUBE_FAST_INFER=1 SHD_CUBE_EVENT_CELLS=1
export CUBE_EARLY=0 CUBE_UNROLL=1 
trap 'echo $? > repair.exit' EXIT
if ! test -e recompiled; then
(
cd wide
sed -i '/for (unsigned i=0; i<carry.copies; ++i)/,+1c\            static_assert(sizeof(carry.parents[0])==1);' training/shd/full_forward.cu
bash training/shd/build_full.sh cube-front cube-forward
bash training/beam/build_cube_batch.sh front link
) >forward.log 2>&1
touch recompiled
fi
while [[ ! -e out/joint/e24/weights.bin || ! -e out/trans/e24/final.bin ]];do sleep 5;done
if test -e fix.log;then while [[ ! -e fix.exit ]];do sleep 3;done; fi
bash training/beam/scale/wide.sh
