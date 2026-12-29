#!/usr/bin/env bash
set -eu
v=$1
shift
cd /root
mkdir -p hidden1
cd hidden1
if [[ ! -e base ]];then tar xf ../route-src.tgz; touch base;fi
if [[ ! -e started$v ]];then
    tar xf ../hidden-src.tgz
    touch started$v
    nohup bash -c 'v=$1; shift; bash training/shd/hidden_ring.sh "$@"; echo $? > status$v' _ "$v" "$@" >run$v.log 2>&1 </dev/null &
fi
date -u;tail -3 run$v.log
