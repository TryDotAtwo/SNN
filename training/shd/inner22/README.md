# INNER22

On a clean RTX 3070 CUDA 12.8.1 Ubuntu 22.04 devel host copy inner21 to /root/inner-src and inner22 to /root/inner22. Run from /root in order with bash: inner22/setup.sh, inner22/sweep.sh, inner22/audit.sh >usage.log, inner22/refine.sh. The setup reuses INNER21 archives and requires network access. Run each stage once. The original device run copied full_forward.o and shd_train_full after preparation completed and linked fast22 again because the initial compilation overlapped preparation.

Post-training pruning, no fine tuning. -2 denotes original sparse threshold with 1/256 amplitude. -1 denotes original coverage rule with 1/1024 amplitude. Nonnegative k denotes largest k absolute masters per row from the coverage checkpoint, ties by lane. Sign is preserved including for zero (positive zero becomes positive for a selected entry). The 32-input endpoint includes the diagonal. Only inference uses the packed masks. Do not train with this override.

Only out22 and trial directories are timed. Each run has 32 warmups. Benchmark CSV includes accuracy, cross entropy, wall times and separately amortized throughput. Trials repeat asynchronous inference on fixed weights. Scores are exploratory on the SHD test split.

usage.log columns are k, enabled links, links that received a spike at least once, total presynaptic spike deliveries before sign cancellation, total source events entering ballots, distinct sources, distinct recipients. Counters cover the separate 2264-sample census. They change scheduling. Do not compare timings in audit. Each source event is weighted by its exact fan-out within the corresponding 32-lane group. These counts exclude regional transport and the classifier.
