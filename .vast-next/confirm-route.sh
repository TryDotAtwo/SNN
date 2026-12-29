set -euo pipefail
cd /root/react
trap 'echo $? > confirm.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export CUBE_COPIES=2 CUBE_QUEUE=1 CUBE_EARLY=0 CUBE_UNROLL=1 CUBE_GRAPH=0 CUBE_PROBE_POLICY=1
export SHD_CUBE_PATH=1 CUBE_EVENT_TICKS=25 CUBE_PATH_MODE=integral
net=cube-front/run
cp cube_route_panel.rs training/beam/cube_route_panel.rs
bash training/beam/build_cube_batch.sh front rust >relink.log 2>&1
for wait in {1..120};do test -e late.exit && break;sleep 3;done
test "$(cat late.exit)" = 0
measure() {
  local arm=$1 name=$2
  export CUBE_LOCAL_MODE=$3 CUBE_LOCAL_SKIP=$4 CUBE_EVENT_RESET=$5 CUBE_ROUTE=$6 CUBE_ROUTE_K=$7
  export CUBE_ROUTE_FILE=${8:-out/$arm/final.gate}
  if ! test -e "out/$arm/${name}_new_summary.csv";then
    "$net" pure-probe "out/$arm" "$name" panel/changes.csv panel/out/integral/integral_test.csv >>probe.log 2>&1
    CUBE_ROUTE_PANEL=original "$net" pure-path-eval "out/$arm" "$name"
    CUBE_ROUTE_PANEL=fresh "$net" pure-path-eval "out/$arm" "${name}_new"
  fi
  if ! test -e "out/$arm/${name}_confirm_summary.csv";then
    CUBE_ROUTE_PANEL=confirm "$net" pure-path-eval "out/$arm" "${name}_confirm"
  fi
}
date -u
if ! test -e out/trans/transgraph_confirm_summary.csv; then
 CUBE_GRAPH=1 CUBE_ROUTE_PANEL=confirm "$net" pure-frontier out/trans transgraph_confirm
fi
measure mixed dense_reset 0 0 1 off 32
measure mixed dense_mem 0 0 0 off 32
measure mixed energy32_on 0 1 1 frozen 32 energy32.gate
measure mixed energy32_mem 0 1 0 frozen 32 energy32.gate
measure mixed energy32_static 0 1 1 static 32 energy32.gate
measure mixed energy23_on 0 1 1 frozen 23 energy23.gate
measure mixed dense_random32 0 1 1 frozen 32 out/frozen32/final.gate
measure lhybrid fixed30 2 1 1 off 32
measure gate32 gate32_on 0 1 1 learn 32
measure gate32 gate32_mem 0 1 0 learn 32
measure gate32 gate32_all 0 0 1 off 32
measure gate32 gate32_static 0 1 1 static 32
measure gate32 gate32_perm 0 1 1 permute 32
measure late32 late32_on 0 1 1 learn 32
measure late32 late32_mem 0 1 0 learn 32
measure late32 late32_all 0 0 1 off 32
measure late32 late32_static 0 1 1 static 32
measure frozen32 frozen32_on 0 1 1 frozen 32
measure catalog36 catalog36_on catalog36 1 1 off 32
measure gate23 gate23_on 0 1 1 learn 23
date -u
tar czf route-final.tgz out/*/*_summary.csv out/*/*_test.csv out/*/*_probe.csv out/*/*_probe.time.csv out/*/*_work.csv routebench.log probe.log confirm.log
echo CONFIRM_DONE
