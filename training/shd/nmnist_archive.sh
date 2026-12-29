#!/usr/bin/env bash
set -eu
mkdir -p panel/nmnist/data; cd panel/nmnist/data
if test -s train.zip && test -s test.zip;then exit 0;fi
if ! test -s archive.zip;then
    curl -fsSL --retry 2 --retry-all-errors --max-time 360 https://data.mendeley.com/public-api/zip/468j46mzdv/download/1 -o archive.zip.part
    mv archive.zip.part archive.zip
fi
unzip -Z1 archive.zip |head -10
for s in test train;do
    if ! test -s "$s.zip"; then
        unzip -p -C archive.zip "*$s.zip" >"$s.zip.part"
        case $s in
          train) digest=20959b8e626244a1b502305a9e6e2031 ;;
          test) digest=69ca8762b2fe404d9b9bad1103e97832 ;;
        esac
        echo "$digest  $s.zip.part"|md5sum -c -
        mv "$s.zip.part" "$s.zip"
    fi
done
