set -eu
until grep -q COMPLETE pair14.log;do sleep 4;done
for k in full thin;do
 bin=second14; if test "$k" = thin;then bin=speechfull;fi
 $bin/shd_train_full --model full-adaptive --hidden 1059840 --seed 1 --train speech/train.bin --batch 16 --lr .0001 --epochs 1 --pilot-samples 512 --out pilot/$k >pilot-$k.log 2>&1
 grep '^train,' pilot-$k.log
done
echo COMPLETE
