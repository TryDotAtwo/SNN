#!/usr/bin/env bash
# One independent training job per schedule, with the same random start.
# Pass the original eval_cube_incremental.sh log to each training host.
set -euo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
export SHD_CUDA_ARCH=sm_89 SHD_CUBE_PATH=1
case ${1:-move} in
    move) dest=out/held; masks=out/move09.hex; scheme=move ;;
    fixed) dest=out/static; masks=out/fixed09.hex; scheme=fixed ;;
    *) echo 'expected move or fixed' >&2; exit 2 ;;
esac
mkdir -p out
sed -n "s/^event blocks=9 schedule=$scheme masks= //p" "${2:-bench.log}" >"$masks"
[[ $(wc -w <"$masks") == 18 ]]
SHD_CUBE_FAST_BACKWARD=1 SHD_CUBE_EVENT_TRAIN=1 bash training/beam/build_cube_batch.sh train >train-build.log 2>&1
CUBE_EVENT_MASKS="$masks" bash training/beam/train_cube_joint.sh "$dest" joint
