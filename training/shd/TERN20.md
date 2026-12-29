# Ternary write control for a resident spiking network

This is a hybrid experiment, not a reproduction of the language model. The network is LOOP15 Zero on the official SHD split (7340 training, 816 validation, 2264 test). It has 1059840 cells in 998 regions, 100 ticks with two-tick pooling, and asynchronous inter-area signals. The previously removed local tensor matrices remain absent. Their change counter stays zero by construction. One shared initialization from loop15-zero.tgz, two additional epochs of end-to-end fine tuning, batch 16, Adam 0.0001, seed 1. The calibration schedule restarts on warm start. Use the best validation epoch per arm. This experiment does not establish how well ternary training from scratch would do.

For 140 aligned regions, let x be the pooled internal spike feature and u=clip(2(x-q),0,1), optionally thresholded at 0.5. The threshold q comes from the existing training calibration. The write gate is sigmoid(-6 + 7u + Wu). Its memory updates as v <- v + gate * (x-v). The other 858 regions use the usual time mean. This is the existing MLGRU-like interpolation, without an extra output gate. Only the 140x140 cross-channel gate projection changes. W is 64 times the FP32 master in floating mode or 0.25 times its ternary sign with dead zone abs(master)<1/512. Gradients use a straight-through estimator through these rounding operations and the original clipped slope for u. All active input, regional dynamics, memory and classifier parameters follow the existing training path.

For arm 3, a block of five warps per time bin generates ballots and tests two sign masks per group of 32 events. The final group has 12 active channels. Packing the weights once per fixed inference checkpoint uses 5600 bytes versus 78400 for the FP32 projection. This is the packed representation only. Training masters remain allocated. Gate inputs come from internal regional activity, not raw single-cell portal bits. The classifier and write interpolation remain floating point. No language modeling or power claim is intended.

## Results
One RTX 3070 for paired inference, 32 warmups then 2264 test recordings, batch-one synchronized wall latency and separate amortized throughput with resident inputs. Training speeds below are means of epoch rates from different RTX 3070 hosts. Single seed, exploratory reused test. Small changes are inconclusive with asynchronous execution.

|Events / W|Val 1 / 2 %|Test %|CE|p50 / p95 us|Examples/s|Gupdates/s|Train examples/s|
|---|---|---:|---:|---|---:|---:|---:|
|Continuous / float|79.78 / 78.06|71.02|0.888|170.03 / 178.40|6484|687|75.75|
|Continuous / ternary|69.85 / 73.16|68.11|0.964|169.83 / 179.05|6458|684|68.92|
|Binary / float|77.33 / 76.72|67.93|0.967|169.20 / 178.29|6444|683|63.91|
|Binary / ternary packed|64.34 / 67.52|65.81|1.033|153.56 / 162.64|6976|739|76.37|
|Binary / ternary scalar, same checkpoint|same|65.24|1.031|162.67 / 170.23|6435|682|same|

In the packed model the learned gate retained 8437 positive and 10109 negative weights, 1054 zeros. 3113 quantized entries changed. Removing its cross-channel term after training gave 9.81% test accuracy. This intervention also changes the magnitude of the write signal. It cannot establish an advantage over a separately trained simpler model.

The scalar and packed gates gave exactly equal values on 224000 shared gate inputs (32 examples x 50 bins x 140 outputs). The same input repeatedly evaluated for 500 launches per kernel with CUDA events took 9.1134 versus 2.3850 us per launch. This isolates the projection and sigmoid, excluding prepacking and event encoding. Independent full evaluations do not replay identical asynchronous spikes. The packed path was 8.4% faster than scalar on this checkpoint and 7.6% faster than the original control in recordings per second.

## Exploratory scale correction
The initial mean absolute effective weight was 1.611, far above the chosen 0.25. After inspecting the initial comparison we set a global power-of-two amplitude of 2 and a dead zone of abs(master)<1/64, then restarted the binary + ternary arm from the same original checkpoint. This follow-up reuses the test benchmark. It is not a blind independent replication.

Validation 75.37% then 72.55%, training 80.61% then 82.59%. Best epoch 1. Test 68.37%, CE 0.959, p50 153.56 us, p95 155.28 us, 6937 examples/s and 735 Gupdates/s on the same GPU. Training averaged 76.35 examples/s. There were 5368 positive and 6485 negative edges, 7747 zeros, and 1720 quantized changes relative to initialization at this scale. Compared to the floating control this is 7.0% higher throughput for a 2.65 percentage point drop in test accuracy. No demonstrated win at equal accuracy. The benefit is specific to this readout gate and this hardware. The memory interpolation was present in the baseline as well, so its independent effect is not isolated.
 
## Reproduction
Use a clean CUDA 12.8 devel Ubuntu 22.04 sm_86 host in /root for each training arm. The archives in timescale/tern20-{0,1,2,3}.tgz contain the setup script boot20 and job20, trained output, epoch logs, generated sources and benchmark. Extract into a reference directory. Run bash reference/boot20 >boot20.log 2>&1 in /root. Set SNN_VALID_IDS unset for all training. For each arm, copy reference/training/shd/tern20.cuh into training/shd after setup and run bash reference/job20 ARM >job20.log 2>&1, replacing ARM with 0, 1, 2 or 3. Jobs use the original loop15-zero.tgz. The zero recurrent_updates column counts only the removed local matrices, not the gate projection.

On the arm 3 host, extract pair20.tgz and run bash pair20.sh. This pulls the other three checkpoints and relinks the inference driver. The two commands with SCALAR20 and NO8 are controls on the same trained model. Run bash diag20.sh to compare shared gate inputs. For scale20.tgz copy the original tern20.cuh to old20 before running correct20, omitting the leading process wait line (a host-specific scheduler guard). The isolated first scale attempt used an inherited 512-example holdout and is excluded. Only the corrected stratified split is compared. All packed evaluations use one process per fixed checkpoint. Callers changing models in the same process must invalidate the packed cache upon checkpoint replacement.

The 32-recording equality test and the isolated timing refer to the 0.25 implementation. Training and quality numbers are not claims of a language-model benchmark, a full ternary network, or an advantage over a state-of-the-art SHD model.
