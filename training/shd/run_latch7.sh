#!/usr/bin/env bash
set -euo pipefail
export PATH=/root/.cargo/bin:$PATH
level=$1
curl -fsSL --retry 5 https://huggingface.co/datasets/TryDotAtwo/snn-gpu-results/resolve/main/timescale/recall6-decay.tgz -o decay.tgz
mkdir source6
tar xzf decay.tgz -C source6
cp source6/{fetch6,async_recall.rs,trace6.cuh,train6.sh} .
bash fetch6 >setup.log 2>&1
# Retain the published training scaffold. Replace only the cell update and its adjoint.
cd training/shd
sed -n '/^\/\/ Optional bistable/,/^}/p' ../../full_dynamics.cuh >mem7
sed -i '/^namespace full_shd {/r mem7' full_dynamics.cuh
for f in instrument_inference.rs instrument_native.rs;do
 sed -n '/if std::env::var_os("SHD_BISTABLE")/,/^    }$/p' ../../$f >rs7
 sed -i '/^    fs::write(output, source)/e cat rs7' $f
done
sed -n '/^#ifdef SHD_LATCH_LEVEL/,/^#endif/p' ../../full_backward.cu >grad7
sed -i '/if constexpr (Local) \*leak_partials += d_voltage \* previous_voltage;/e cat grad7' full_backward.cu
grep -q SHD_LATCH_LEVEL full_backward.cu
cd ../..
export SHD_BISTABLE=1
sed -i "s/-DRECALL6=/-DSHD_LATCH_LEVEL=${level}f -DRECALL6=/g" train6.sh
bash train6.sh 1 >train6.log 2>&1
for f in fine/region_{training,inference}_device.cuh;do test "$(grep -c 'full_shd::membrane_step' "$f")" = 2;done
echo COMPLETE
