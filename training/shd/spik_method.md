# Native SpikCommander on SHD

The C++17 runner uses LibTorch for dense tensor operations, batch normalization and AdamW. Its CUDA/C++ LIF implementation runs membrane updates over each trace, explicitly stores the pre-reset voltage for backward and uses the author's hard reset, detached-reset gradient and ATan surrogate. Hard reset and state advance apply to every membrane, including silent neurons.

The implementation follows the public SHD forward path from the [author code](https://github.com/JackieWang9811/SCommander/blob/main/spikcommder.py), [backbone](https://github.com/JackieWang9811/SCommander/blob/main/module/spikcommander_backbone.py) and [configuration](https://github.com/JackieWang9811/SCommander/blob/main/best_config_SHD_former.py). SEE uses the 7-tap temporal convolution. MSTASA preserves the Q/K/V projections, centered 41-bin local gate, global gate and 9-tap V context. SCR-MLP preserves both channel projections, expand/split/31-tap depthwise convolution/concatenate/contract and the residuals. The readout applies 20-way softmax at each time bin and sums it over the clip.

## Model size and residency

For width `D`, SCR hidden width `H` and depth `L`, the encoder has `2D` tick-updated LIF neurons. Every backbone has `8D` tick-updated attention neurons and `3D + 1.5H` tick-updated SCR neurons. The global gate advances one more population of `D` once per clip in each backbone. It broadcasts its single result to all ticks. The 20 readout scores have no membrane state.

| Configuration | D | H | L | Neurons advanced every tick | Additional neurons advanced once per clip | Total neurons | Parameters |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Author SHD shape | 128 | 128 | 1 | 1,856 | 128 | 1,984 | 190,664 |
| Matched default | 384 | 512 | 197 | 984,192 | 75,648 | 1,059,840 | 284,273,320 |
| Matched wide pilot | 192 | 21,248 | 31 | 1,053,888 | 5,952 | 1,059,840 | 273,302,648 |
| Matched shallow pilot | 192 | 86,752 | 8 | 1,058,304 | 1,536 | 1,059,840 | 281,504,448 |
| Matched shallow2 pilot | 96 | 352,448 | 2 | 1,059,648 | 192 | 1,059,840 | 148,539,088 |
| Matched shallow1 pilot | 96 | 705,664 | 1 | 1,059,744 | 96 | 1,059,840 | 148,634,376 |
| Matched original expansion ratio | 1,152 | 1,152 | 68 | 981,504 | 78,336 | 1,059,840 | 816,581,408 |

Each configuration uses the author residual stack and a single encoder and readout. The default's FP32 weights, gradients and AdamW moments occupy 4.24 GiB before activations. The wide pilot exchanges many narrow blocks for fewer blocks with wider SCR expansions. This reduces the number of kernel launches and increases the per-block activations needed in training. Training stores one residual boundary tensor per block and recomputes each block during reverse propagation. The recomputation repeats the dropout masks and uses batch statistics while advancing running statistics once. This trades one extra training forward per batch for the activation memory needed to run on an 8 GiB card. The original expansion ratio would require 12.17 GiB for those FP32 arrays alone. Its inference and readout-only configurations remain available.

`--shape shallow` tests whether eight serial backbone blocks train more stably than the 31-block wide pilot at the same neuron count. The eight blocks keep the same SEE, attention, SCR-MLP, LIF and readout operators. The optimizer arrays occupy 4.19 GiB, and a single FP32 trace at the expanded width takes about 265 MiB at batch 8 before the other activations and workspace. Measure the peak at batch 4 and batch 8 in smoke mode before selecting a training batch.

`--shape shallow2` and `--shape shallow1` keep the same operators and move more of the matched neuron count into the SCR expansion. FP32 weights, gradients and AdamW state occupy about 2.21 GiB for either shape. One expanded FP32 trace at batch 1 occupies about 134 MiB for two blocks and 269 MiB for one block. Start smoke testing at batch 1 to account for the remaining activations and convolution workspace.

## Shared comparison protocol

Inputs are the same 100 × 140 SHDBIN01 spike counts over 1.4 seconds. MSTASA masks Q/K after the last occupied bin. All 100 ticks advance the temporal LIF populations. The paper used its own time bins, clock and augmentation. This runner uses the common count representation and no augmentation. It holds out the same stratified 10% of the training file as the Rust runner and selects a trained checkpoint on validation accuracy, then loss, starting at epoch 1. The official test file is evaluated after checkpoint selection.

`--mode random` evaluates the Xavier-initialized model. `--mode readout` learns only the classification matrix and freezes the encoder and running normalization buffers. It captures the encoder traces once, records the cache time separately and calls the encoder during official test. `--mode full` updates the model's trainable parameters with AdamW. All three modes use the same seed convention and all their reported test results come from the complete native forward.

`--mode benchmark` restores a checkpoint and scores full clips at batch 1. It uses the Rust runner's test-order seed, 32 warmups and 512 timed clips by default. It reports synchronous request latency as mean, p50 and p95 and reports end-to-end throughput with one synchronization for all timed clips. With `--out` it writes the aggregate and per-clip timings in CSV. Reported wall time includes the CUDA synchronization, native readout and framework overhead. It excludes file loading and host-to-device dataset upload. The once-per-clip gates have a separate count and remain included in elapsed time. The centered convolutions and global gate use frames later in the clip, so the complete-clip metric and causal tick latency are distinct.

Add `--cuda-graph` to benchmark a frozen CUDA checkpoint with graph replay. The runner captures the entire dense, convolutional and spiking forward plus the readout on a dedicated stream. Each request copies its resident clip into a fixed input buffer before replay and consumes its scores on that stream. Before timing, up to eight real clips must agree with eager on per-tick logits, aggregate scores and predicted classes. The log includes bitwise agreement and maximum absolute differences. Capture setup is timed separately. Eager remains the default. The CSV identifies the backend.

For a short comparison, run both backends against the same checkpoint with `--benchmark-only --benchmark-samples 16 --benchmark-warmup 4`. Use the same precision and feature file. This skips the separate pass over the entire test split.

FP32 is the default. `--precision tf32` allows reduced-precision products in CUDA GEMMs and convolutions. `--precision bf16` enables 16-bit dense CUDA operators for training or inference. `--precision fp16` is available for inference. The LIF dynamics, readout reduction, optimizer state and master weights use FP32 in every mode. Record the precision with the accuracy and speed.

`--clip-grad MAX_L2` optionally caps the global gradient norm after accumulation and before AdamW. Its FP64 reduction keeps the norm finite for finite FP32 gradients. Training logs show the raw norm, the norm after the applied scale and how many optimizer steps required clipping. An infinite or NaN gradient aborts before AdamW can consume it. This flag changes optimization and leaves the data split, validation and inference unchanged.

In full training, `--clip-grad-per-stage` splits the same gradient budget between SEE, every backbone block and the head. With `G` stages, each stage is capped at `MAX_L2 / sqrt(G)`, so the combined norm stays within `MAX_L2` while a large gradient in one stage cannot shrink gradients elsewhere. The raw and applied metrics still show the combined norm. The default remains global clipping.

`--surrogate-alpha` changes only the ATan slope used by CPU and CUDA backward. The author SHD default is 5.0 and a slope of 2.0 is available for a training pilot. The hard-reset membrane and spike outputs are identical for both slopes. Use `--validation-only --train-limit 256 --validation-limit 128` for a short comparison on the training file. This mode keeps the epoch metrics and selected validation score in the log and writes no checkpoints or official test scores.

`--loss-temperature T` divides the summed class scores by `T` only inside cross-entropy, in training and in reported validation, test and benchmark loss. The default of 1.0 preserves the author loss. The model's forward scores and predicted classes are independent of this setting for a fixed checkpoint.

In full training and training smoke tests, `--lr-scr-wide-scale S` sets the AdamW rate to `--lr × S` for the SCR expand and contract matrices, its expanded depthwise convolution, and the two expanded batch normalization layers. The other parameters, including SEE and the head, use `--lr`. With the default of 1.0, AdamW uses its original single group.

## Build and verification

```sh
bash training/shd/spik_build.sh /path/to/libtorch /path/to/build
/path/to/build/spikcommander --self-test --device cpu
/path/to/build/spikcommander --self-test --device cuda:0
/path/to/build/spikcommander --smoke-train --shape wide --train /path/to/train140.bin --precision bf16 \
  --batch 4 --smoke-steps 10 --smoke-warmup 2 --clip-grad 1
```

The pilot uses distinct rows from the same shuffled training split across all optimizer steps and logs warmed clips per second and peak CUDA memory. It never opens the official test. For equal measurement volume after two warmup steps, use 34 steps at batch 1, 10 at batch 4, and 6 at batch 8. Each case then times 32 warmed clips. The self-test uses the original 128-wide shape. It checks the parameter count, a hand-derived hard-reset membrane trace, the surrogate gradient at both alpha values, overflow-safe gradient clipping, normalized class scores, and per-parameter parity between direct autograd and the recomputing backward. It checks that recomputation leaves running-statistic counters alone.
