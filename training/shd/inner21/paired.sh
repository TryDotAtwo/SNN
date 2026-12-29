set -eu
# Run on ternary arm after run.sh 1, from an unpacked copy of this directory.
src="$(cd "$(dirname "$0")" && pwd)"
cd /root
export PATH=/root/.cargo/bin:$PATH
# Build the original baseline in a separate source tree or preserve it during boot.
test -x speechfull/shd_train_full
for x in prepPair pre21 measure21 speed21 logicBuild cacheFP end21;do cp "$src/$x.sh" "$x";done
for x in prepPair pre21 measure21;do bash "$x" >"$x.log" 2>&1;done
bash "$src/cover.sh" >cover.log 2>&1
for x in speed21 logicBuild;do bash "$x" >"$x.log" 2>&1;done
run21(){
 SNN_REPORT_SPIKES=1 "$1"/shd_train_full --model full-adaptive --hidden 1059840 --seed 1 --test speech/test.bin --benchmark-checkpoint "$2" --benchmark-warmup 32 --out "pair21/$3" >"$3-pair.log" 2>&1
 echo "$3";grep -m1 RESOURCE "$3-pair.log";tail -1 "pair21/$3/benchmark.csv";tail -1 "pair21/$3/activity.csv"
}
for k in cover21 opt21 logic21;do run21 "$k" outcover/weights.f32le "$k" >>timings21.log;done
cp timings21.log after21.log
echo DONE >>after21.log
cp "$src/cover.sh" cover
sed -n '/^run21()/,$p' "$src/paired.sh" | sed '/^echo DONE/,$d' >after21
bash end21 >end21.log 2>&1
bash cacheFP >cacheFP.log 2>&1
