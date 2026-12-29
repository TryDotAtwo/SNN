# INNER21 — ternary recurrence at 1,059,840 cells

SHD, seed 1. Same LOOP15 Zero starting checkpoint, two further epochs of end-to-end fine tuning, batch 16, Adam rate 0.0001. The pretrained inputs, neuronal parameters, inter-area links and MIX14 head were trainable. New local master matrices started at zero. Surrogate gradients include local recurrent credit through the transposed projection, gradients from previous-tick spikes, observed inter-area transport and straight-through weight projection. There were 7340 training, 816 validation and 2264 official test examples. Best validation accuracy selects each checkpoint. The original reference reuses TERN20 arm 0 with these settings. This is exploratory research on a reused benchmark.

## Paired inference

One RTX 3070, batch one, warmed with 32 recordings, resident dataset to classification and loss. Synchronized per-example wall latency and separately amortized throughput. Measurements on the same physical GPU in serial, with a pause between series after the failed 152-register launch. All successful launches used 46 blocks of 416 threads and 96300 bytes of shared memory per block, one resident block per SM. Each example has 100 ticks. The asynchronous schedule can change predictions between builds of the same mathematics.

|Variant|SHD test %|CE|p50 / p95 us|Records/s|Gupdates/s|Registers / local bytes per thread|
|---|---:|---:|---|---:|---:|---|
|Original Zero, no local matrix|71.38|0.877|192.77 / 197.29|5519|585|121 / 0|
|FP16 local sparse gather|74.78|0.735|13120.22 / 13654.70|76|8|128 / 48|
|Same FP16 with shared weights|74.43|0.739|3227.65 / 3383.92|308|33|128 / 24|
|Ternary 1/256, inline packing|72.84|0.809|425.46 / 466.07|2397|254|128 / 32|
|Same 1/256, prepacked|73.06|0.821|401.82 / 440.61|2535|269|128 / 32|
|Coverage 1/1024, prepacked|71.86|0.854|400.25 / 436.69|2511|266|128 / 32|
|Coverage, exact half2 conversion|71.51|0.858|367.23 / 375.55|2768|293|128 / 32|
|Coverage, conversion and XOR|72.48|0.852|319.22 / 327.26|3161|335|128 / 56|

The optimized coverage build is 10.26x faster than this shared FP16 implementation but loses 1.94 percentage points. This is not a comparison against an optimized dense Tensor Core baseline. It is 42.7% below the original throughput. A separate spike census counted 20110270766 hidden spikes over 2264 examples for the XOR build (about 28.1 billion spikes/s at this throughput).

## Architecture and attribution

There are 552 compute warps with 60 groups of 32 cells per warp. The old architecture had no local matrices. New recurrence connects each group to its own previous spikes including self. Two matrices per warp each serve 24 groups and the third serves 12. This gives 33914880 possible connections sharing 1695744 local coefficients, not independent weights per connection. A ballot collects each group's events. Each receiving lane has a positive and negative mask per bank. The signed sum equals popc((events XOR negative) AND (positive OR negative)) minus popc(negative). The last count is constant over time. For amplitude 1/1024, adding the signed sum to the half encoding of 1+32/1024 then subtracting that offset in FP16 is exact over [-32,32]. 128 registers fit. A 152 register experiment had zero resident blocks, so it contributed no timing.

Both new architectures use signed ternary regional routes over up to 30 portal spikes with threshold 0.5. Only the local matrix arithmetic differs between the new FP16 and ternary architectures. The original Zero comparison also changes transport. Input, gains, bias, adaptation, leak, threshold and readout remain floating point.

Validation by epoch, then training examples/s on separate RTX 3070s:
* Original 79.78%, 78.06%, about 76/s from TERN20.
* FP16 79.41%, 79.41%, about 28/s.
* Ternary 1/256 79.29%, 79.04%, about 31/s. 162177 nonzero local parameters, 2288628 active links reaching only 193080 cells. Clearing local matrices after training gave 70.36% against 73.06% with the same packed kernel.
* Coverage 79.17%, 80.64%, about 30/s. Threshold 1/2048, amplitude 1/1024. Retain the strongest non-self entry per row even below threshold. In an all-zero row start with the next lane. This changes both amplitude and coverage. Master changes vs initialization: 1695232 local, 1059840 biases, 13248 thresholds, 13246 leaks, 3612 dynamics, 140 input gains, 17802 route masters. Selected epoch two has 316298 positive, 1260572 negative and 118874 zero local coefficients. 31988556 active local links reaching all 1059840 cells. Only 486 route codes changed, leaving 7227 positive, 10575 zero and no negative regional links. Coverage of local inputs does not imply every cell fires or contributes. Clearing local matrices in the trained coverage network gave 72.00% versus 71.86% with the ordinary packed implementation. This comparison gives no clear evidence for a useful contribution to accuracy from the dense local recurrence. The CE changed from 0.854 to 0.868.

## Artifacts

Files in this directory: inner21-0.tgz (FP16), inner21-1.tgz (ternary), results21.tgz (cache comparison and nested pair21.tgz with outcover/weights.f32le and complete timing CSVs). For training on fresh CUDA 12.8 devel sm86 hosts use boot21, the saved local21.cuh, route21.cuh and back21.cuh, then patch21 ARM and train21. For FP16 set HYBRID_REGION_TICK_UNROLL=1 in training/shd/build_full.sh before patch21. The FP16 archive includes the earlier generation script for the abandoned dense build, use the archived sparse local21.cuh. For the original control preserve the Zero binary built with buildspeech before applying the patches. Use the checked-in sequential runner in training/shd/inner21, not the host-specific process waits inside raw logs and scripts. Training requires the public LOOP15 archive. No input recordings are included.
