# Reproduce the two-ear study

[Study plan](protocol.md) · [Delayed cue](delayed-choice.md) ·
[Public dataset](https://huggingface.co/datasets/TryDotAtwo/snn-gpu-results/tree/main/research/gpu-snn/acoustic)

Use a Linux CUDA study host and a clean work directory outside the checkout.
The reference host was a single RTX 4090, power limit 450 W, Ryzen 9 7900X,
driver 580.173.02, Ubuntu 24.04 and CUDA 12.8.1 devel. The limit is not a
measurement of power draw. Build dependencies include nvcc, a C++17 compiler,
Bash, coreutils and rustc (1.75.0 here). Use the full public tree including
`.vast-next`, `training` and `research/gpu-snn`. The source snapshot and the
training preparation verify the native CUDA inputs. No installation in a
system Python environment is required.

The data path used Python 3.12 with NumPy 1.26.4 and SciPy 1.11.4. The compact
baselines used PyTorch 2.6.0+cpu with one CPU thread. Install these packages on
the study host. NumPy and SciPy need a BLAS implementation. The large
postprocessing solves used OpenBLAS 0.3.26 on 12 physical CPU cores. Use
the number of cores assigned to the process. Thread count can affect timing and low-order floating-point bits.
Training and evaluation require enough device capacity for the complete
cooperative launch. The CPU scripts retain dense arrays in RAM and store raw
numeric traces. The reference host had 64 GB of RAM and a 24 GB work disk.

## Provenance

[Initial plan](https://github.com/TryDotAtwo/SNN/blob/0ae5b848706240c603503544d01a8c61e29d78d2/research/gpu-snn/acoustic/protocol.md)
preceded scene generation. [Primary source](https://github.com/TryDotAtwo/SNN/tree/13a1eb25c1cfd04e21263031d17418251d5424a8/research/gpu-snn/acoustic)
contains the 10-class build, acoustic controls and runtime. The trainer and
the reference evaluator were built from the same CUDA source. The optional
spike retrieval code, temporal probes and delayed task are present in the
[combined analysis snapshot](https://github.com/TryDotAtwo/SNN/tree/152768673de1b2cfdbc133aa024c39b144fcdca5/research/gpu-snn/acoustic).
It can run both studies end to end. The delayed task has its own
[prior plan](https://github.com/TryDotAtwo/SNN/blob/50d99237dcbda0f02142bcf902d5f5ee59cb6db7/research/gpu-snn/acoustic/delayed-choice.md).

Use [FSDD](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/26eb9aaf76e81b692f806f9140c2d2777410d7a1),
[BBC](https://github.com/bbc/bbcrd-brirs/tree/c88a293ed81f4aa820bcbc4138f951552819e001)
and [Surrey](https://github.com/IoSR-Surrey/IoSR_ListeningRoom_BRIRs/tree/d36af1bbd0f4083a9f9ee678ff8f499044e851a7)
at the pinned revisions. The generator retrieves only the required public
inputs and the Surrey documentation. FSDD and BBC use CC BY-SA 4.0.
Jon Francombe's [IoSR Listening Room Multichannel BRIR dataset](https://doi.org/10.15126/surreydata.00813511)
uses CC BY 4.0. See the [dataset attribution](https://huggingface.co/datasets/TryDotAtwo/snn-gpu-results/blob/main/research/gpu-snn/acoustic/README.md)
before sharing derivatives. Code here is Apache-2.0, original documentation
and measurement tables CC BY 4.0.

## Commands

Run in Bash. Set A to the absolute path of this directory. Set W to an
empty scratch directory. The two tasks use different
output directories. An existing partial `weights.f32le` is not proof that
an epoch schedule has completed. Use a fresh workspace for a clean run.

```bash
set -eu -o pipefail
A=/path/to/SNN/research/gpu-snn/acoustic
W=/path/to/work
mkdir -p "$W"
cd "$W"
unset SNN_RETAIN STUDY_SPLIT STUDY_TRAIN_ARM SNN_VALID_IDS STUDY_GRAPH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
workers=$(python3 -c 'import os;print(len(os.sched_getaffinity(0)))')
python3 -u "$A/build.py" build >build.log 2>&1
python3 -u "$A/scenes.py" data --out folds >gen.log 2>&1
python3 -u "$A/network.py" build folds >net.log 2>&1
for arm in spatial local mono stereo; do
  python3 -u "$A/controls.py" folds --variants "$arm" >"$arm.log" 2>&1
done
python3 -u "$A/probes.py" direct folds >direct.log 2>&1
bash "$A/observe.sh" . "$workers" >observe.log 2>&1
python3 -u "$A/totals.py" . main
python3 -u "$A/package.py" . public --which baseline snn diagnostic activity report
```

This uses the same input arrays for every corresponding arm. `network.py`
trains a checkpoint in each separate subdirectory, checks the projected
groups and uses the clocked evaluator for the output. The full reference
and the pretrained intervention share checkpoint bytes. Fresh heads and
association classifiers read only the resulting frozen responses. An offline
linear probe records −1 in time_ns. See [association](association.md) and
[probe controls](probes.md).

```bash
python3 -u "$A/delayed.py" data cue >cue-gen.log 2>&1
for arm in spatial local onebit; do
  python3 -u "$A/controls.py" cue --variants "$arm" >"cue-$arm.log" 2>&1
done
bash "$A/run-delayed.sh" . "$workers" >cue-net.log 2>&1
OPENBLAS_NUM_THREADS="$workers" python3 -u "$A/routing.py" fit cue >routing.log 2>&1
python3 -u "$A/routing.py" report cue >>routing.log 2>&1
python3 -u "$A/totals.py" . delayed
python3 -u "$A/package_delayed.py" . public --which baseline snn counts routing routing_report report
```

The additional CPU analyses use the frozen, saved outputs. Run them
from the same directory. The default fold order matches the published rows.

```bash
OPENBLAS_NUM_THREADS="$workers" python3 "$A/retention_groups.py" cue --out groups
OPENBLAS_NUM_THREADS="$workers" python3 "$A/temporal_transfer.py" cue --out transfer
OPENBLAS_NUM_THREADS="$workers" python3 "$A/binding.py" cue --out binding
python3 "$A/apply_side.py" cue --out apply
python3 "$A/direction_loss.py" cue --out direction
python3 "$A/frozen_side.py" cue --out frozen
python3 "$A/frozen_groups.py" cue groups --out frozen-groups
python3 "$A/wire_codec.py" folds cue --out wire-cost.csv
```

The first seven commands above use only the public numerical outputs.
The final command needs both locally generated sets of microphone packets.
Unpack cue-baseline-F, cue-snn-F, cue-routing-F and each cue-ARM-spikes-F
into the same directory for every fold, retaining the cue/F subpaths.
The same schedules appear in multiple archives. The source revisions for
these analyses are [regional](https://github.com/TryDotAtwo/SNN/commit/2acb9821c79eb9045cfd4bfcc864f68f596d3eeb),
[temporal](https://github.com/TryDotAtwo/SNN/commit/521fe6022fd82d4ee4a5e9864ffa3e22fafa626d),
[paired target readout](https://github.com/TryDotAtwo/SNN/commit/4e54fc5fde6e524fa5f20d04bbf07cc9821fd027)
[log loss](https://github.com/TryDotAtwo/SNN/commit/eab2d6455755186a9a5f36e456bdf781b4d61775)
[no refit](https://github.com/TryDotAtwo/SNN/commit/af22872d1837bf037bcce5824ef0e34aff3a809b)
and [group readout](https://github.com/TryDotAtwo/SNN/commit/2489ee53ba67fb078f2a8a226f69ecc0df1e3de9).

See [retention](retention.md) and [readout routing](routing.md).
The reference run reused one host and one build. Independent CPU jobs could
overlap ongoing GPU training. All full-network jobs used one GPU sequentially.
Wall time varies with the system. Only the inference evaluator enforces
synchronized network ticks. The archived training procedure retains its asynchronous
regional delivery. Seeds therefore do not guarantee bitwise reproduction of
training across runs. To isolate evaluation, use the archived selected
weights, original inputs and the clocked evaluator.

## What the bytes mean

Every 14 ms, each microphone processes only its own 224-sample Hann window
ending at the current hop of 112 samples. The first hop is left padded.
The FFT excludes DC. Fourteen consecutive groups of eight bins supply RMS
magnitude and a central complex coefficient with nonnegative half-waves
of its real and imaginary parts. Positive and negative parts occupy separate
bytes. Left and right features alternate. The gain follows the Cauchy bound
for a unit-norm Fourier atom and reference frame RMS of 2. This falls short
of a uniform bound on transient amplitude. See the number of outputs at
code 255 in each data.json. The input uses the inherited current
gain times log(1+byte). Each frame can be encoded at its end. Our runtime
passes the complete sequence in one call, so this is not a live network
latency measurement.

For a fixed scene, dry utterances start together. Motion interpolates the
measured emissions at +30°, 0°, −30° over the shorter utterance. Delayed
taps preserve their emission position. At the end of the shorter word
the longer voice remains at the endpoint. Time-varying propagation delay
and Doppler are not separately simulated. The chirp uses the same physical
directions and independent sensor noise. Output condition labels never
enter the classifier. In the delayed study the generators deliberately
eliminate acoustic and encoder carryover between segments.

The 0 dB convention uses equal mean power over both orientations and both
ears through the longer dry duration, limited by the full recording
window. The noise sample itself extends through the full window. For the
delayed task the speech segment is then truncated to its first 80 frames.
This is not an instantaneous SNR guarantee for either microphone or
for the cropped suffix. Reported truncation counts concern the dry
utterances, not the complete late reverberation tails.
