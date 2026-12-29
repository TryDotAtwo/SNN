set -euo pipefail
cd /root/react
trap 'echo $? > routebench.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export CUBE_COPIES=2 CUBE_QUEUE=1 CUBE_EARLY=0 CUBE_UNROLL=1 CUBE_GRAPH=0 CUBE_PROBE_POLICY=1
export CUBE_EVENT_TICKS=25 CUBE_PATH_MODE=integral
net=cube-front/run
mkdir -p panel
tar xf ../moves.tgz -C panel
tar xf ../ev-control.tgz
tar xf ../local25-lhybrid.tgz out/lhybrid
moves=panel/changes.csv
roots=panel/out/integral/integral_test.csv
measure() {
  local arm=$1 name=$2
  if test -f "out/$arm/${name}_new_summary.csv";then return;fi
  export CUBE_LOCAL_MODE=$3 CUBE_LOCAL_SKIP=$4 CUBE_EVENT_RESET=$5 CUBE_ROUTE=$6 CUBE_ROUTE_K=$7
  export CUBE_ROUTE_FILE="out/$arm/final.gate"
  "$net" pure-probe "out/$arm" "$name" "$moves" "$roots" >>probe.log 2>&1
  CUBE_ROUTE_PANEL=original "$net" pure-path-eval "out/$arm" "$name"
  CUBE_ROUTE_PANEL=fresh "$net" pure-path-eval "out/$arm" "${name}_new"
}
until test -e pipeline.exit;do sleep 3;done
test "$(cat pipeline.exit)" = 0
date -u
if ! test -e out/trans/transgraph_new_summary.csv;then
  CUBE_GRAPH=1 CUBE_PATH_MODE=trans "$net" pure-probe out/trans transgraph "$moves" "$roots" >>probe.log 2>&1
  CUBE_GRAPH=1 "$net" pure-frontier out/trans transgraph
  CUBE_GRAPH=1 CUBE_ROUTE_PANEL=fresh "$net" pure-frontier out/trans transgraph_new
fi
measure mixed dense_reset 0 0 1 off 32
measure mixed dense_mem 0 0 0 off 32
measure lhybrid fixed30 2 1 1 off 32
measure gate32 gate32_on 0 1 1 learn 32
measure gate32 gate32_mem 0 1 0 learn 32
measure gate32 gate32_all 0 0 1 off 32
measure gate32 gate32_perm 0 1 1 permute 32
measure gate32 gate32_static 0 1 1 static 32
for wait in {1..240};do
   count=0
   for a in frozen32 gate23 catalog32 shuffle32 catalog36;do
     if ! test -f "$a.tgz"; then continue;fi
     if ! test -f "out/$a/final.io";then tar xf "$a.tgz" "out/$a";fi
     case $a in
        frozen32) measure "$a" frozen32_on 0 1 1 frozen 32 ;;
        gate23) measure "$a" gate23_on 0 1 1 learn 23
                measure "$a" gate23_mem 0 1 0 learn 23
                measure "$a" gate23_all 0 0 1 off 23
                measure "$a" gate23_perm 0 1 1 permute 23 ;;
        *) measure "$a" "${a}_on" "$a" 1 1 off 32
           measure "$a" "${a}_all" "$a" 0 1 off 32 ;;
     esac
     count=$((count+1))
   done
   if test "$count" = 5;then break;fi
   sleep 4
done
date -u
test "$count" = 5
tar czf route-paired.tgz out/*/*_summary.csv out/*/*_test.csv out/*/*_probe.csv out/*/*_probe.time.csv out/*/*_work.csv routebench.log probe.log
echo BENCH_DONE
