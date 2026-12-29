#!/usr/bin/env bash
set -eu
cd /root
side=$1
dir=/root/equal$side${2:-}
[[ $side == 3 || $side == 4 ]]
if [[ -e $dir/started ]];then tail -4 "$dir/run.log"; exit 0; fi
mkdir -p "$dir"
cd "$dir"
tar xf ../route-src.tgz
tar xf ../ysrc.tgz
tar xf ../equal.tgz
mkdir -p out joint
m=18; if [[ $side == 4 ]];then m=36;fi
for f in "hard$m.csv" "panel-$m-1.bin";do
   if [[ -f ../react/out/$f ]];then cp "../react/out/$f" out/;else cp "../react/base/$f" out/;fi
done
cp ../react/out/joint/e80/{final.f32le,final.io,weights.bin} joint/
touch .cube-experiment-copy started
nohup bash -c 'bash training/beam/distance/equal.sh "$1"; echo $? > status' _ "$side" >run.log 2>&1 </dev/null &
date -u
