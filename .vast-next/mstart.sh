set -euo pipefail
cd /root/react
trap 'echo $? > masks.exit' EXIT
bash training/beam/fit_cube_incremental.sh
tar czf trained9.tgz out/move09.hex train-build.log out/held/{final.io,final.f32le,weights.bin,perm.bin,fit.log,epochs.csv,*_work.csv,*_summary.csv,*_test.csv}

