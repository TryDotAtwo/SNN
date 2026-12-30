# Frozen split-kernel vertical test: same decisions, different algorithms
This is a single CPU implementation study, not a GPU speed measurement, overall pretraining-quality win, or a new language-validation run. We used only WikiText train bytes already fixed by the branch. The endpoint is two actual greedy decisions in the raw last-successor predictor followed by a literal forward pass over the new checkpoint. Every backend starts from the same collapsed routing, uses the same passes and complete candidate sets, and applies the same deterministic strict-improvement and tie policy. A train-live singleton's promotion is skipped only because it cannot change this objective on the observed stream; not a universal unseen-data equivalence. Exactness is verified by full candidate-vector equality, current loss, chosen ID and final exact forward loss for every implementation and both orders. The same choices from a common start imply the same final routing.

Three single-threaded C++17 implementations:
1. Literal optimized scalar trajectory replay for each key and the baseline; O((K+1)T) evaluations. No Python or interpreted inner loop.
2. Dense transposed candidate matrix: writer fills a consecutive row across lanes, except its own reroute column (restore its previous bank value and update that column's extra slot); reader scores the current candidate-contiguous bank row then corrects its own rerouted column. The baseline occupies one extra column. 32-bit window accumulators reduce to 64-bit global counts; this contract guards window length. The actual compiled bulk symbol contains YMM byte-equality, widening and integer-add instructions; separate exact snippet and binary identity below. No full baseline-replay optimization is smuggled into timings.
3. Sparse last-writer/before-run mechanism in the previous proof. Per query only a promotion of q or of the last writer in its current slot can alter the result; update at most two counters. Reinitialization of per-key state at every real reset is charged. The general argument does not rely on byte frequencies. O(T+K) correction visits, plus actual explicit per-window array reinitialization and input/candidate construction.

Dispatch is a callable library-like path, not an operator picking one backend after the fact. For multiple windows it executes all eligible kernels on the first true 256-step sequence, charges the selectors, compares all resulting scores, reuses one result and processes the remainder with the fastest one-window candidate. With a single window there is no remaining work to purchase with calibration: it uses sparse directly. This is a measurable heuristic, not a theoretically best selector; it conflates setup with reusable marginal work and can suffer measurement variation. Pilot timings are already inside selector time, not additive a second time.

**Actual result.** One pinned Intel Xeon Platinum 8573C logical CPU, GCC 14.2.0, -std=c++17 -O3 -march=native, two order-counterbalanced executions. No /dev/nvidia0. On 10,914,816 targets, first candidate set K=193, second K=192. Every backend accepts byte 32 (+429,154 correct) and then byte 101 (+159,010), final 773,866 correct. This studies cost at identical training objective outcomes and identical checkpoint, not a new held-out quality estimate.
| Resident input, full two-step path | Forward order | Reverse order |
|---|---:|---:|
| Scalar replay | 8.1981 s | 8.0541 s |
| Dense, vectorized | 0.98395 s | 1.01240 s |
| Sparse | 0.22330 s | 0.22611 s |
| Auto | 0.64103 s (bulk, sparse) | 0.22785 s (sparse, sparse) |

This scalar replay is not a proof about the fastest possible direct implementation: a prepared candidate-specific route table could remove per-token key comparisons and must be charged if used. The direct sparse path is about 4.4x faster than the strong dense path in this measured domain; not a hardware-universal factor or competitive ratio. **Auto correctness passes; reliable speed selection does not.** Its first-decision sparse pilot ran in 52.81 microseconds in one order and 2.71 in the other; the dense pilot was ~10.20 both times. The cause of the observed timing difference was not established. The total calibration cost was small here, but one decision's downstream opportunity cost was not. Two observations do not establish a timing distribution. More generally a single t(1) does not identify startup and marginal cost even if t(n) is guaranteed affine and measured without error.

**Timing boundaries.** Per run includes copy/convert resident bytes, scan for train-live symbols and default read, candidate generation, any actual selector, scoring two stages, accepted changes, and the final real literal pass. Input acquisition + Parquet decoding is shared, measured separately at 12.9703s; reading stdin into the executable, process launch, calibration framework and independent correctness comparison are not each four separately timed per-mode deployments. Once-per-cold-build cost separately measured at 1.67215s (same SHA); that measured recompile was not part of the original resident runtimes. Charging the common 12.97s alone changes the dense/sparse comparison to roughly 1.06x before compilation, not 4.4x. Process-wide child RSS (Python runner) 214,200 KiB, not an isolated per-backend resident memory (fork/exec and Python are possible confounders); no per-backend peak-memory claim. In the compiled algorithms, the dominant logical scratch is dense O((B+1)(K+1)) state bytes plus 4-byte local and 8-byte cumulative counters/column; sparse one 256-byte per-key last-value array, one int64 per-key gain, and B last-key/old-value/previous-run records. Cached corpus/raw input copies and the training program dominate these small scratch differences. Actual peak/DRAM traffic or GPU occupancy per kernel unmeasured.

**Reproduction and native evidence.** Exact sources `bench.cpp` and `run.py`, stdout `backend.json`. Compile `c++ -std=c++17 -O3 -march=native -Wall -Wextra bench.cpp -o bench`; `python3 run.py ./bench` reads the fixed public train parquet. Native code depends on CPU/compiler; byte-for-byte reproducibility needs the same build environment (stdin `-x c++ -` was used). SHA-256 of the actually run and separately recompiled executables: 3d08847f8f59188f95494a4a141b15d8392457457b411b80a1511a91f800d4fe. Binary inspected with `objdump -Cd` and demangled bulk symbol:

```asm
00000000000051e0 <bulk(Input const&, unsigned long, unsigned long, int, std::vector<int, std::allocator<int> > const&)>:
    57e8:	c5 dd 74 02          	vpcmpeqb (%rdx),%ymm4,%ymm0
    57fa:	c4 e2 7d 30 c8       	vpmovzxbw %xmm0,%ymm1
    5812:	c4 e2 7d 30 c0       	vpmovzxbw %xmm0,%ymm0
    581c:	c5 ed fe 50 80       	vpaddd -0x80(%rax),%ymm2,%ymm2
    5821:	c5 f5 fe 48 a0       	vpaddd -0x60(%rax),%ymm1,%ymm1
    5841:	c5 f5 fe 48 c0       	vpaddd -0x40(%rax),%ymm1,%ymm1
    5846:	c5 fd fe 40 e0       	vpaddd -0x20(%rax),%ymm0,%ymm0
    5893:	c4 a1 79 74 04 01    	vpcmpeqb (%rcx,%r8,1),%xmm0,%xmm0
    58af:	c4 e2 79 30 c8       	vpmovzxbw %xmm0,%xmm1
    58c3:	c4 e2 79 30 c0       	vpmovzxbw %xmm0,%xmm0
    58cd:	c5 e9 fe 10          	vpaddd (%rax),%xmm2,%xmm2
    58d1:	c5 f1 fe 48 10       	vpaddd 0x10(%rax),%xmm1,%xmm1
    58ee:	c5 f1 fe 48 20       	vpaddd 0x20(%rax),%xmm1,%xmm1
    58f3:	c5 f9 fe 40 30       	vpaddd 0x30(%rax),%xmm0,%xmm0
```

For a potential GPU path (not measured), the first consumer is the batch of correction counts needed for the next greedy choice. A dense mapping might assign candidate columns to adjacent lanes to coalesce the row, then block-reduce across independent reset windows; a sparse mapping might run independent windows per warp/block and reduce the one or two dynamically chosen counter updates while respecting sequential dependencies inside a window. Dynamic contention, staging/launch, conversion, register pressure, synchronization and moving the next selected update would all need measurement on actual hardware before claiming a speedup. Immediate scientific decision: retain sparse as the measured resident incumbent for this facility, reject the one-window selector as reliable, and evaluate a new resumable/chunk allocation mechanism on independently fixed data rather than retuning these figures.