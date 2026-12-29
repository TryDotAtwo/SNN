set -euo pipefail
cd /root/react
trap 'echo $? > cells.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
test "$(cat combo.exit)" = 0
tar xf cell-src.tgz
rustc --edition 2021 training/shd/instrument_native.rs -o cube-front/instrument_native
cube-front/instrument_native .vast-next/inside_fold_schedule/region_snn_device.cuh cube-front/region_training_device.cuh
for i in {1..100};do test -s out/trans/final.bin && break;sleep 2;done
bash training/beam/eval_cube_fast25.sh . cells
tar czf cells.tgz out/joint/{early_cells,dense_cells,two_cells}_{summary,test,work}.csv out/trans/transformer_{summary,test}.csv logs/{early_cells,two_cells}.log cells.log
date -u
