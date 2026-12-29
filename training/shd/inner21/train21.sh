set -eu
unset SNN_VALID_IDS
export PATH=/root/.cargo/bin:$PATH
b=(inner21/shd_train_full --model full-adaptive --hidden 1059840 --seed 1)
"${b[@]}" --train speech/train.bin --batch 16 --epochs 2 --lr .0001 --init-checkpoint init21 --out out21 >train21.log 2>&1
"${b[@]}" --test speech/test.bin --benchmark-checkpoint out21/weights.f32le --benchmark-warmup 32 --out bench21 >bench21.log 2>&1
tail -1 bench21/benchmark.csv
echo DONE
