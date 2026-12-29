set -eu
f=training/shd/shd_full_cuda.cu
cat mix14.cuh >>training/shd/write8.cuh
sed -i '
 /encode10<<</s/trace8<<<.*/mix14<<<grid(998),threads>>>(features_.get(),a8_.get(),state6_.get(),training?d8_.get():nullptr);/
 /encode10<<</,/if (++pending == batch_/ {
 s/CUBLAS_OP_T, readout_width, classes, \&one, readout,/CUBLAS_OP_T, 998, classes, \&one, readout,/
 s/readout_width, bind3_.get(), 1/998, state6_.get(), 1/
 s/grad_readout<<<grid(readout_parameters), threads>>>(bind3_.get()/grad14<<<grid(998*classes), threads>>>(state6_.get()/
 s/grad6_\.zero();.*;route10<<</back14<<<grid(998),threads>>>(readout,error_.get(),a8_.get(),d8_.get(),regional_error_.get(),regions_.get());route10<<</
 }
' "$f"
grep -E 'mix14<<<|grad14<<<|back14<<<|998, state6_' "$f" >matched14
test "$(wc -l <matched14)" = 4

