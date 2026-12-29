#!/usr/bin/env bash
set -eu
unset SHD_SUM_WARPS SHD_IO_WARP SHD_SERVICE_STATS
for v in "$@";do
 (
  export SHD_SUFFIX="_$v"
  case "$v" in
   base) ;;
   one*) export SHD_SUM_WARPS=1;;
   two*) export SHD_SUM_WARPS=2;;
   io*) export SHD_SUM_WARPS=2 SHD_IO_WARP=1;;
   three*) export SHD_SUM_WARPS=3;;
   *) exit 2;;
  esac
  if [[ $v == *stats ]];then export SHD_SERVICE_STATS=1;fi
  echo "$v"
  bash training/shd/width.sh 12 128 sample 216
 )
done
