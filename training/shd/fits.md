# FiTS on the shared SHD panel

This build runs two dense feedforward spiking layers with 128 and 1,059,712 neurons. Each of the 1,059,840 neurons carries membrane, adaptation and two all-pass states and has one spike output per tick. The linear readout uses the second-layer spike counts and adds no spiking neurons. Unequal widths preserve the authors’ two-layer model while allowing the dense matrices to fit on an 8 GiB GPU. [FiTS SHD setup](https://arxiv.org/html/2605.13071v2#S4.SS2) · [Author network at `8fe7e376`](https://github.com/kaistmm/FiTS/blob/8fe7e376bae13fe75f357dcfbff6adf9c45f1077/fits/models.py)

The neuron follows the author implementation with semi-implicit FS, a continuous-time target frequency and the two-stage TDF-II all-pass cascade. It uses the nested mixing from the author code, a strict `> 1` spike threshold, and subtractive reset of the mixed voltage. For the common 100 × 140 SHD count encoding, the step is 14 ms, with the original 40 ms membrane and 200 ms adaptation constants. Target frequencies start on the logarithmic range 1–16 Hz. Adam caps the frequency coordinate at the 0.95× Jury coupling bound, equivalent to about 19.8525 Hz. [Author recurrence](https://github.com/kaistmm/FiTS/blob/8fe7e376bae13fe75f357dcfbff6adf9c45f1077/fits/reference.py) · [Author stability bound](https://github.com/kaistmm/FiTS/blob/8fe7e376bae13fe75f357dcfbff6adf9c45f1077/fits/frequency.py)

The model has 163,214,356 scalar parameters. Of these, 5,299,200 are intrinsic FiTS parameters, and 1,059,840 are hidden-layer biases. Dense hidden projections use FP16 operands with FP32 accumulation. Master weights, Adam, the internal temporal recurrence, and readout are FP32. The second layer is tiled over neurons. Full training evaluates the sample’s shared loss before recomputing each tile with the same dropout and reversing all 100 ticks. It accumulates the first layer’s feedback across all tiles. Inference uses deterministic dropout-free execution and generates no random numbers per sample.

A short pilot at the same `0.0003` learning rate for all parameters produced a sharp cross-entropy increase after two updates. About one million correlated spike counts can move a logit substantially when their classifier weights step together. The revised default keeps the requested hidden learning rate and scales classifier weights and bias by `FITS_READOUT_LR_SCALE=0.01`. At `--lr 0.0003`, the classifier uses `0.000003`. The multiplier is positive and can be overridden at runtime.

```bash
bash training/shd/fits_build.sh build/fits
build/fits/shd_train --model full --batch 16 --epochs 1 --lr 0.001 --seed 1 \
  --train train140.bin --test test140.bin --out results/fits
build/fits/shd_train --model full --benchmark-checkpoint results/fits/weights.f32le \
  --test test140.bin --benchmark-warmup 32 --benchmark-samples 512 --out results/fits-benchmark
```

`full` trains both hidden layers and the readout. `full-readout` computes the same dropout-free features as evaluation, keeps each sample’s pooled spike counts for its classifier gradient, and applies Adam only to the classifier. Its first 568,080,384 checkpoint bytes remain identical to those from `full-random --epochs 0 --seed` with the same seed. The shared driver’s `recurrent_updates` column reports the number of intrinsic coefficients changed in the last optimizer batch for this backend. FiTS has no inter-neuron feedback connections.

`FITS_PROGRESS_INTERVAL=256` reports completed training samples, cumulative loss, accuracy, and throughput. It accepts zero to disable progress or any interval of at least 256. Leave it disabled when timing training without intermediate synchronization. Inference ignores progress reporting.

`FITS_ARCH`, `FITS_FIRST_WIDTH`, and `FITS_TILE_WIDTH` are build options. The defaults are 86, 128 and 65,536. Changing only the tile size leaves the checkpoint format unchanged. Changing the first width changes the layer shapes and the checkpoint format while keeping the total spiking neuron count fixed.

```bash
c++ -O2 -std=c++17 training/shd/fits_check.cpp -o fits_check
./fits_check
```

The CPU check compares TDF-II against direct-form filtering over two 100-tick trajectories and checks the surrogate backward derivatives against finite differences around the same trajectories.
