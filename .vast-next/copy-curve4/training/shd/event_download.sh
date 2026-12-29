#!/usr/bin/env bash
set -euo pipefail
root=$PWD
mkdir -p panel
get() {
    local file=$1 digest=$2;shift 2
    if test -s "$file";then return;fi
    for url;do
        if curl -sfSL --retry 1 --connect-timeout 10 --speed-limit 10240 --speed-time 25 --max-time 480 "$url" -o "$file.part" &&
            echo "$digest  $file.part" | md5sum -c - ; then
            mv "$file.part" "$file";return
        fi
    done
    return 1
}
fetch() (
    mkdir -p "panel/$1/data"; cd "panel/$1"
    case "$1" in
      gesture|speech) bash "$root/training/shd/run_paired_events.sh" "$1" fetch ;;
      ntid)
        path='scl/fi/1x4lxt9yyw25sc3tez8oi/n-tidigits.hdf5?e=2&rlkey=w8gi5udvib2zqzosusa5tr3wq&dl=1'
        get data/ntid.hdf5 360a2d11e5429555c9197381cf6b58e0 "https://dl.dropboxusercontent.com/$path" "https://www.dropbox.com/$path" ;;
      nmnist) (cd "$root"; bash training/shd/nmnist_archive.sh) ;;
    esac
)
if [[ $1 == paired ]];then
    fetch speech & a=$!;fetch gesture & b=$!; wait "$a";wait "$b"
else fetch "$1"; fi
