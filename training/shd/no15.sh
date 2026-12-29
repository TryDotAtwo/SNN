set -eu
until grep -q READY14 job14.log;do sleep 5;done
cat >>cut14 <<'END'

for f in "$1"/region_{training,inference}_device.cuh;do
 grep -q 'add_half_synapses(drive, w, source);' "$f"
 sed -i '/add_half_synapses(drive, w, source);/d' "$f"
done
END
sed '/^bash go14/d' thin14 >modify15
bash modify15
f=training/shd/full_backward.cu
sed -i '/const TensorTile dest = layout.tensors\[target.tensor\];/,/^        const int fragment = cell \/ pair_cells;/{ /const int fragment = cell/!d; }
 /__global__ void gradient_tensor(/,/^}/ { /const std::uint32_t\* initial_spikes) {/a\    return;
 }' "$f"
grep -A3 '__global__ void gradient_tensor' "$f" |grep -q 'return;'
! grep -q 'tensor_error = fmaf(outgoing_delta' "$f" || exit 3
sed -i 's/if (mode8 != 1 \&\& updated == 0) throw std::runtime_error("training made no recurrent weight changes");/if (updated != 0) throw std::runtime_error("inactive local slots changed");/' training/shd/shd_full_cuda.cu
grep -q 'inactive local slots' training/shd/shd_full_cuda.cu
export PATH=/root/.cargo/bin:$PATH
bash go14
