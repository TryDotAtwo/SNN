set -eu
bash job14 2 >job14.log 2>&1
sed -i 's/--epochs 8/--epochs 16/' go14
if test "$1" = 1;then bash thin14;fi
