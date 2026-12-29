set -euo pipefail
cd /root/react
trap 'echo $? > combo.exit' EXIT
test "$(cat carry.exit)" = 0
bash fastsuite.sh . combine
tar czf combo.tgz out/joint/{plain_early,plain_two,half_two}_{summary,test,work}.csv logs/{plain_early,plain_two,half_two}.log combo.log
date -u
