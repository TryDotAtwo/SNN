set -eu
g++ -O3 stats21.cpp -o stats21
./stats21 init21 init21 "$1"
./stats21 init21 out21/weights.f32le "$1" >stats21.txt
tar czf inner21-$1.tgz boot21 job21 job21.log build21 patch21 train21 train21.log bench21.log local21.cuh route21.cuh back21.cuh stats21.cpp stats21.txt reset21.cpp cut14 out21 bench21 training/shd/{full_backward.cu,full_transport.cu,shd_full_cuda.cu} inner21/region_{training,inference}_device.cuh
stat -c%s inner21-$1.tgz
sha256sum inner21-$1.tgz
tail -4 out21/epochs.csv
cat stats21.txt
tail -1 bench21/benchmark.csv
