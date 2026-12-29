set -eu
export PATH=/root/.cargo/bin:$PATH
until grep -q READY14 job14.log;do sleep 4;done
sed -i '/^    prepare_inference$/a\    bash /root/cut14 "$build"' training/shd/build_full.sh
f=training/shd/full_backward.cu
sed -i '
 /const int out_id = target.cuda/s/target.cuda\[fragment\]\[tap\]/-1/
 /cuda_error = fmaf(__half2float(later\[pair.input_cell\[0\]/,+1d
 /gradient\[first_input_weight/d
 /gradient\[pair.first_return/d
' "$f"
! grep -q 'pair.first_return' "$f" || exit 2
bash go14
