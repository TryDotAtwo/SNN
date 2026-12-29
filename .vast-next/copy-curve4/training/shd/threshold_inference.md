# Per-module thresholds in native SHD inference

One logical compute warp has 12 Tensor tiles followed by 12 CUDA groups. The FP16 threshold image contains 552 consecutive rows of 24 halfs, or 26,496 bytes. Row order follows the warp ID encoded in the scheduler plan and used by the weight slab. A CUDA pair compares its low and high half with adjacent group thresholds. Both halves of a Tensor fragment compare against its tile threshold. Spike encoding and hard reset remain unchanged.

`prepare_inference_thresholds` rounds FP32 master parameters to FP16 once after parameter changes. `Uniform` reads the first half of a uniform image. `Registers` loads one packed word in each of the first twelve warp lanes before the timestep loop. Indexed warp shuffles broadcast those words during the loop. `Constant` reads from a device-wide constant bank. Call `upload_inference_constant_thresholds` after packing and before timing the first consumer of a new image. Synchronize model changes with any other stream using this bank. `Fixed` retains the compile-time threshold of 1.

## Offline instruction check

The following observations are from the packed-mod SM86 cubin, CUDA 12.8.1, `--maxrregcount=128`, tick unroll 1, MMA before receive 0 and CUDA epilogue 0. All four entries use 128 registers per thread.

| Access | Stack frame, bytes | Compiler-reported spill stores / loads, bytes |
|---|---:|---:|
| Fixed | 0 | 0 / 0 |
| Uniform | 8 | 4 / 12 |
| Constant | 8 | 4 / 16 |
| Registers | 16 | 12 / 44 |

In the first compute-route specialization of the constant entry, the loop runs from PC `0x1a50` through the back edge at `0x2df0`. Eight constant loads use a warp-uniform base, `c[0x3][R20+offset]`, and together cover 48 bytes. Five 64-bit loads cover offsets 8 through 47, one 32-bit load covers offsets 4 through 7, and two 16-bit loads cover offsets 0 through 3. The compiler grouped neighbouring requests while preserving loads inside the loop.

In the register entry the corresponding loop spans `0x1ac0..0x3040`. Its threshold word comes from a predicated `LDG.E.CONSTANT R23, [R38.64]` at `0x0b00`; this is a read-only **global** load. The body broadcasts the word from a selected lane with `SHFL.IDX`. The compiler's spill totals above cover the entire kernel and all specialized paths. Inspect a different toolkit's cubin with `cuobjdump --dump-sass` before attributing the same instruction counts to it.

`verify_full_inference.cu` compares every integer ROI/bin count with counts reconstructed from the training forward tape. The test changes both logical-warp and group thresholds, and includes fixed and shared controls. It freezes the portal weights and biases so independent asynchronous runs observe identical empty portal publications. This test covers numerical agreement under controlled input and routing.
