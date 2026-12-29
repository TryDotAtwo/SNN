# CAP24 — where capacity comes from

Rust FP32 CPU, one seed. Run reproduce24.sh from this folder. The CUDA translation is compiled only. No GPU timings or measured residency are claimed.

### Matched streams

Each episode randomly interleaves 2–4 writes per address. A write uses one of four value channels at amplitude 7–11, fixed per address within an episode. The query has its own channel and comes last. Paired examples swap the last two values of a randomly queried address while keeping channel totals identical. The query is sampled after generating all writes. The classifier sees only terminal spikes or the terminal GRU state. We train input weights, bias, recurrent projections, gate offsets and thresholds for the spiking cells, and the linear decoder. The GRU trains all parameters. Each run uses 5120 samples, 1024 validation samples, Adam for 8 epochs, best validation, and 1024 new test pairs. Each independent group shares parameters with the others. The input address selects a group. This is a fixed routing prior. Within that group the model must learn which value to keep. Training uses a single group with as many addresses as that group handles. Reducing group size also concentrates supervision on fewer address labels.

Test rows in cap24- and micro24- CSV files contain test, tag, total addresses, extra writes per address, total cells, allocated parameters including unused input rows, accuracy %, both orders correct %, spike % in the selected group. Only the queried group is evaluated in this functional sweep since groups never communicate. This shortcut is excluded from the online study below. Training rows contain tag, epoch, validation, normal, accuracy %, spike %. GRU spike fields are unused.

| 16 addresses, 128 SNN cells | Accuracy % | Both orders correct % |
|---|---:|---:|
| One group of 128 | 37.35 | 11.23 |
| Two groups of 64 | 52.25 | 26.07 |
| Four groups of 32 | 79.10 | 62.21 |
| Eight groups of 16 | 92.09 | 84.18 |
| Sixteen groups of 8 | 100 | 100 |

At four groups of 32, GRU reached 99.95%. At 64 total cells, 16 groups of 4 GRU cells achieved 100% versus 75.68% for spike cells. These scores establish no special SNN capacity advantage.

### All-address streaming

online24.rs updates all 131072 independent states in interleaved order and performs nondestructive queries on copies. No replay. One weight set trained on one address is shared across the whole array. Million-cell refers to the dynamic state count of 131072 x 8. There is no cross-address recurrence. The all-address task stores 262144 payload bits, recoverable by a direct 32 KiB array. SNN-8 needs 4 MiB of FP32 membranes plus spike bits, excluding alignment. GRU-4 needs 2 MiB of FP32 state. Neither is a sensible replacement for indexed memory when inputs are already decoded.

In online24 each pass writes every address in random order. Values and amplitudes vary on each write. At 32 passes both SNN-8 and GRU-4 scored 100% for amplitudes 7–11. At 3–6 they scored 73.94% and 85.29%. In jitter24, one initial pass is followed by 917504 uniform random writes with replacement. The same value sequence and addresses are replayed for all encodings. Native, weak, clip and unit9 respectively use 7–11, 3–6, constant 7 and constant 9 on both writes and queries. SNN-8 recovered 131068, 101581, 131072 and 131070 values. GRU-4 recovered 131072, 111869, 131072 and 131072. Amplitude has no target information in this generator. Simply discarding amplitude is not a generic solution for real sensor signals.

### CUDA candidate

Build bank24.cu using nvcc -std=c++17 -arch=sm_86 -O3 -Xptxas=-v bank24.cu -o bank24. Run in this folder with the SNN-8 and GRU-4 single-address weights. CUDA 12.5 Windows compilation reported 32/38/64 registers per thread for SNN-8 at 1/2/4 addresses per thread and 30/33/42 for GRU-4, zero spills. At four per thread a 128-thread block uses 8192 SNN registers, so 256 blocks fit by register count alone on 46 SMs with 65536 registers each. Verify actual occupancy at runtime.

This code tests a balanced dense schedule of 32 writes and one final query per address, including device input and classification. It does not time packing, host transfers, skewed writes, or routing. Direct retrieval can be optimized by the compiler to only the last write. This is valid for the terminal task. Results must not be presented as full streaming or million-cell communicating SNN performance.
