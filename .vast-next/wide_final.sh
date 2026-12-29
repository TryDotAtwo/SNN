#!/usr/bin/env bash
set -euo pipefail
cd /root/snn
root=$PWD
out="$root/run/out/wide_final"
mkdir -p "$out"
export PATH="/usr/local/cuda/bin:${HOME}/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="$root/run/ring:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
exec > >(tee "$out/progress.log") 2>&1
stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }

stage setup
cp wide_final.sh "$out/"
nvidia-smi --query-gpu=name,uuid,driver_version,pci.bus_id,power.limit --format=csv > "$out/gpu.csv"
printf 'variant,compute_warps,Q,C,L\n' > "$out/geometry.csv"
variants=()
printf '' > "$out/build.SHA256"
for entry in "$@"; do
    IFS=: read -r name physical metrics <<< "$entry"
    lib="$root/run/opt/$name/libregion_snn.so"
    if [[ "$name" == desktop11 ]]; then lib="$root/run/desktop/libregion_snn.so"; fi
    test -s "$lib"
    awk -F, -v name="$name" -v warps="$physical" 'NR==2 && $11>=.255 && $11<.265 && $12>=.465 && $12<.475 && $13>=3.065 && $13<3.075 {printf "%s,%d,%s,%s,%s\n",name,warps,$11,$12,$13; pass=1} END {exit !pass}' "$metrics" >> "$out/geometry.csv"
    variants+=("$name" "$lib")
    sha256sum "$lib" >> "$out/build.SHA256"
done
cp /root/.snn-gpu-stop-deadline "$out/stop_deadline_epoch.txt"
nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu --format=csv -lms 250 > "$out/telemetry.csv" &
telemetry=$!
trap 'kill "$telemetry" 2>/dev/null || true' EXIT
stage paired_relays
for seed in 1 2 17 37; do
    run/wide_mid_sweep 31 "$seed" 0 "${variants[@]}" > "$out/seed$seed.csv" 2> "$out/seed$seed.log"
done
{
    printf 'variant,compute_warps,neurons,Q,C,L,seed1_Tups,seed2_Tups,seed17_Tups,holdout_seed37_Tups,min_Tups,above_1_8_all,p10_step_us_min,p90_step_us_max\n'
    awk -F, '
        FNR==1 {next}
        FILENAME==ARGV[1] {geometry[$1]=$2 SUBSEP $3 SUBSEP $4 SUBSEP $5; next}
        {
            n[$1]=$5; rate[$1,$3]=$9
            if (!lo[$1] || $7<lo[$1]) lo[$1]=$7
            if (!hi[$1] || $8>hi[$1]) hi[$1]=$8
            if (!min[$1] || $9<min[$1]) min[$1]=$9
        }
        END {
            for (x in n) {
                split(geometry[x],g,SUBSEP)
                printf "%s,%d,%d,%s,%s,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%s,%.6f,%.6f\n",x,g[1],n[x],g[2],g[3],g[4],rate[x,1],rate[x,2],rate[x,17],rate[x,37],min[x],(min[x]>1.8?"yes":"no"),lo[x],hi[x]
            }
        }
    ' "$out/geometry.csv" "$out"/seed*.csv | sort -t, -k3,3nr -k11,11nr
} > "$out/final_summary.csv"
for target in overall w12; do
    row=$(awk -F, -v target="$target" 'NR>1 && $12=="yes" && (target=="overall" || $2==12) {print; exit}' "$out/final_summary.csv")
    test -n "$row" || continue
    name="${row%%,*}"
    printf '%s\n' "$name" > "$out/$target.winner"
done
overall=$(cat "$out/overall.winner" 2>/dev/null || true)
w12=$(cat "$out/w12.winner" 2>/dev/null || true)
qualified=()
if test -n "$overall"; then qualified+=("$overall"); fi
if test -n "$w12" && [[ "$w12" != "$overall" ]]; then qualified+=("$w12"); fi
stage validation
for name in "${qualified[@]}"; do
    lib="$root/run/opt/$name/libregion_snn.so"
    if [[ "$name" == desktop11 ]]; then lib="$root/run/desktop/libregion_snn.so"; fi
    dir="$root/run/wide_winner/$name"
    mkdir -p "$dir"
    cp "$lib" "$dir/libregion_snn.so"
    rustc --edition=2021 -O region_snn.rs -L "native=$dir" -L "native=$root/run/ring" -l dylib=region_snn -l dylib=hybrid_ring -C "link-arg=-Wl,-rpath,$dir:$root/run/ring" -o "$dir/region_snn"
    "$dir/region_snn" --relay --check --ticks 256 > "$out/$name.trace.log" 2>&1
    "$dir/region_snn" --relay --poll 0 --ticks 300000 --samples 9 --seed 2 > "$out/$name.long.csv" 2> "$out/$name.long.log"
    for tool in memcheck synccheck; do
        timeout -k 5s 75s compute-sanitizer --tool "$tool" --error-exitcode=99 "$dir/region_snn" --relay --poll 0 --ticks 1001 --samples 1 > "$out/$name.$tool.log" 2>&1
    done
    sha256sum "$dir/libregion_snn.so" "$dir/region_snn" >> "$out/winner.SHA256"
done
if test -n "$overall"; then
    dir="$root/run/wide_winner/$overall"
    set +e
    timeout -k 5s 70s ncu --clock-control none --cache-control none --kernel-name 'regex:region_snn::kernel.*false.*true' --launch-count 1 --section SpeedOfLight --section LaunchStats -o "$out/nsight-$overall" "$dir/region_snn" --profile --relay --poll 0 --ticks 30000 --seed 2 > "$out/$overall.ncu.log" 2>&1
    printf '%s\n' "$?" > "$out/$overall.ncu.status"
    set -e
fi
stage done

