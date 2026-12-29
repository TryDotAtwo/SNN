set -eu
until grep -q COMPLETE job13.log;do sleep 5;done
g++ -O3 -march=native -std=c++17 analyze13.cpp -llapacke -lopenblas -o analyze13
OPENBLAS_NUM_THREADS=4 ./analyze13 >results.csv
cat results.csv
