set -eu
export PATH=/root/.cargo/bin:$PATH
cat >cut14 <<'CUT'
set -eu
for f in "$1"/region_{training,inference}_device.cuh;do
 grep -q 'sum = __hfma2(weight, unpack_half2(source.b' "$f"
 sed -i '
 s/for (int e = 0; e < inputs; ++e)/for (int e = 0; e < 0; ++e)/g
 s/if constexpr (vector == 1)/if constexpr (false)/g
 s/if constexpr (vector == 2)/if constexpr (false)/g
 s/if constexpr (Relay \&\& lattice_return_pairs)/if constexpr (false)/g
 s/^ *drive.b\[slot % 2\] = pack_half2(__hfma2(extra_return\[g\], previous, dst));/                            (void)0;/
 s/^ *sum = add_float_synapse(sum, return_weights.*;/                            (void)0;/
 ' "$f"
 grep -q 'e < 0;' "$f"
done
CUT
cp pristine/shd/full_backward.cu training/shd/full_backward.cu
sed -i '/bash \/root\/cut14/d' training/shd/build_full.sh
sed '/^bash go14/d' thin14 >revert15
bash revert15
sed -i 's/if (updated != 0) throw std::runtime_error("inactive local slots changed");/if (mode8 != 1 \&\& updated == 0) throw std::runtime_error("training made no recurrent weight changes");/' training/shd/shd_full_cuda.cu
sed 's/speechfull/clean15/g' buildspeech >cleanbuild
bash cleanbuild
clean15/shd_train_full --model full-adaptive --hidden 1059840 --seed 1 --train speech/train.bin --batch 16 --lr .0001 --epochs 1 --pilot-samples 512 --out pilot/clean >pilot-clean.log 2>&1
grep '^train,' pilot-clean.log
cmp speechfull/full_inference.o clean15/full_inference.o && echo IDENTICAL || true
SNN_REPORT_SPIKES=1 clean15/shd_train_full --model full-adaptive --hidden 1059840 --seed 1 --test speech/test.bin --benchmark-checkpoint thin16.f32le --benchmark-warmup 32 --out pair/clean >clean-eval.log 2>&1
tail -1 pair/clean/benchmark.csv
echo COMPLETE
