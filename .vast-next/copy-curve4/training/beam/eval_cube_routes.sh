#!/usr/bin/env bash
# From the repository root, after the front build in CUBE_ROUTING.md.
set -euo pipefail
if [[ $# != 1 || -z $1 ]]; then
    echo "usage: bash training/beam/eval_cube_routes.sh NEW_DIRECTORY" >&2
    exit 2
fi
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"
net=cube-front/run
[[ -x $net ]] || { echo "Build $net first (see training/beam/CUBE_ROUTING.md)" >&2; exit 1; }
cube=results/beam/cube3
routes=$cube/route25
moves=$cube/path25/paired/changes.csv
roots=$cube/path25/paired/out/integral/integral_test.csv

# The CLI writes CSVs beside its checkpoint. Give it only private copies.
mkdir -- "$1"
dest=$(cd -- "$1" && pwd -P)
out=$dest/paired/out
mkdir -p "$out" "$dest/bin"
stage() {
    local arm=$1 src=$2
    mkdir "$out/$arm"
    cp "$src/final.io" "$src/final.f32le" "$out/$arm/"
    if [[ -f $src/final.gate ]]; then cp "$src/final.gate" "$out/$arm/"; fi
}
stage mixed "$cube/segments25/mixed/out/mixed"
stage lhybrid "$cube/local25/lhybrid/out/lhybrid"
declare -A weights
for arm in gate32 gate23 frozen32 late32 catalog32 catalog36 shuffle32; do
    weights[$arm]="$routes/$arm/out/$arm"
    if [[ -n ${CUBE_RETRAINED:-} ]]; then weights[$arm]="$CUBE_RETRAINED/$arm"; fi
    stage "$arm" "${weights[$arm]}"
done
mkdir "$out/trans"
cp "$cube/path25/paired/out/trans/final.bin" "$out/trans/"
cp "$routes/energy/"energy{23,32}.gate "$out/mixed/"

for tool in cube_route_results cube_move_report cube_route_usage; do
    rustc --edition=2021 -O "training/beam/$tool.rs" -o "$dest/bin/$tool"
done

export CUBE_COPIES=2 CUBE_QUEUE=1 CUBE_EARLY=0 CUBE_UNROLL=1 CUBE_GRAPH=0
export CUBE_PROBE_POLICY=1 CUBE_EVENT_TICKS=25 CUBE_PATH_MODE=integral
unset CUBE_REPLAY_TRACE CUBE_CHANGE_ROOTS CUBE_COMPARE_ENDPOINTS CUBE_LOCAL_AUDIT
unset CUBE_EVENT_ONCE CUBE_ONSET CUBE_CALIBRATION_OUTPUT CUBE_RESPONSE_TABLE CUBE_RESPONSE_MODE

# Run a single fixed-move probe per mode, then independent warmed searches.
evaluate() {
    local dir=$1 name=$2 panels=$3 entry=$4
    CUBE_PATH_MODE=${5:-integral} "$net" pure-probe "$dir" "$name" "$moves" "$roots" >>"$dest/probe.log" 2>&1
    CUBE_ROUTE_PANEL=original "$net" "$entry" "$dir" "$name"
    CUBE_ROUTE_PANEL=fresh "$net" "$entry" "$dir" "${name}_new"
    if [[ $panels == 3 ]]; then
        CUBE_ROUTE_PANEL=confirm "$net" "$entry" "$dir" "${name}_confirm"
    fi
}
measure() (
    local dir=$out/$1
    export CUBE_LOCAL_MODE=$4 CUBE_LOCAL_SKIP=$5 CUBE_EVENT_RESET=$6
    export CUBE_ROUTE=$7 CUBE_ROUTE_K=$8 CUBE_ROUTE_FILE=${9:-$dir/final.gate}
    evaluate "$dir" "$2" "$3" pure-path-eval
)

CUBE_GRAPH=1 evaluate "$out/trans" transgraph 3 pure-frontier trans
#       weights   name              panels local  skip reset route    K  optional gate
measure mixed     dense_reset       3      0       0    1     off     32
measure mixed     dense_mem         3      0       0    0     off     32
measure lhybrid   fixed30           3      2       1    1     off     32
measure gate32    gate32_on         3      0       1    1     learn   32
measure gate32    gate32_mem        3      0       1    0     learn   32
measure gate32    gate32_all        3      0       0    1     off     32
measure gate32    gate32_perm       3      0       1    1     permute 32
measure gate32    gate32_static     3      0       1    1     static  32
measure frozen32  frozen32_on       3      0       1    1     frozen  32
measure gate23    gate23_on         3      0       1    1     learn   23
measure gate23    gate23_mem        2      0       1    0     learn   23
measure gate23    gate23_all        2      0       0    1     off     23
measure gate23    gate23_perm       2      0       1    1     permute 23
measure catalog32 catalog32_on      2      catalog32 1  1     off     32
measure catalog32 catalog32_all     2      catalog32 0  1     off     32
measure shuffle32 shuffle32_on      2      shuffle32 1  1     off     32
measure shuffle32 shuffle32_all     2      shuffle32 0  1     off     32
measure catalog36 catalog36_on      3      catalog36 1  1     off     32
measure catalog36 catalog36_all     2      catalog36 0  1     off     32
measure mixed     energy32_on       3      0       1    1     frozen  32 "$out/mixed/energy32.gate"
measure mixed     energy32_mem      3      0       1    0     frozen  32 "$out/mixed/energy32.gate"
measure mixed     energy32_static   3      0       1    1     static  32 "$out/mixed/energy32.gate"
measure mixed     energy23_on       3      0       1    1     frozen  23 "$out/mixed/energy23.gate"
measure mixed     dense_random32    3      0       1    1     frozen  32 "$out/frozen32/final.gate"
measure late32    late32_on         3      0       1    1     learn   32
measure late32    late32_mem        3      0       1    0     learn   32
measure late32    late32_all        3      0       0    1     off     32
measure late32    late32_static     3      0       1    1     static  32

# Additional measure calls go above this line. Aggregate only this new run.
"$dest/bin/cube_route_results" "$dest"
"$dest/bin/cube_move_report" "$out"/*/*_probe.csv >"$dest/response.csv"
"$dest/bin/cube_route_usage" "${weights[late32]}/final.gate" "$routes/energy/energy32.gate" \
    "${weights[gate23]}/final.gate" "${weights[gate32]}/final.gate" \
    "${weights[frozen32]}/final.gate" >"$dest/usage.csv"
