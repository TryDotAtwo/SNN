# QCG1 actual TRAIN-only source/query model
Frozen after one authorized fit, 2026-12-31 12:05 UTC. Source/prereg independently audited before access. Exact original TRAIN source/query SHA 95ec8ddb6400bdbb4bf16f2a6e4f788a724d7d1e5af29c15c84ab7e2a320d789. No answers, graph labels, old validation input, evaluator, external data or target-dependent path filtering.

## Actual model and fit
Frozen QCT1 1107 B SHA 563e0006ba2e150c742848f4ae1f1cc89e411bd82f953854a2cbd02fd6c4de90; previously learned global QCC1 1116 B SHA 3874c549e0a477465693663716ea82b2f036fbb0727fcb5206cf27564ee2f1b5. New QCG1 1142 B SHA b37ba052330058ed97be47f927eba473d4021ed8773589b8be71311ad5b800cd, actual +26 B, fixed K=19. Embedded QCT topology/counts/STOP unchanged. Three learned shared rational gate ticket rows: OFF (1,0) assigned to 159 of 172 declared QCT IDs, (1,127) to 5, (5,11) to 8. Maximum ticket bit width 7; actual raw CP is variable integer wire, not a fixed-7-bit whole language model. Max QCT suffix depth3. Selected parent-inheritance map 21 B versus global-default31 and dense44 (same gate map). No hidden unpriced row dictionary.

Source/query file 473480 encoded JSONL B, 1000 exact unique raw pairs, 31723 query bytes, 150 observed context IDs. Initial exact QCC NLL bits [31116.72134399414,31116.798065185547], new [26715.765167236328,26716.737426757812] from directed telescoped all-use gain. Paid gain over identical frozen QCC [4192.060638427734,4192.956176757812] bits, actual raw gain around 4400.5 bits / 14.14% extra NLL reduction. Positive each of 12 strict accepted moves out of 46 distinct actual exact trial wires, zero ambiguous. Full last FP-generated neighborhood exhausted, not optimum across all possible gate rows/maps. The fixed K/global family was not refit. 34065 changed-frame exact replays across 46 trials (versus 46000 if every trial replays all 1000, not a speed claim); initial1000 separate. Exact directed full CP price acceptance only; FP rank never evidence. Parent-inheritance max-sum proxy selected candidate and actual raw+byte score accepted. Independent-position relaxation not used in actual run.
Full process 37.48557049700321 s including import/setup/preparation, actual peak 100752 KiB, cap129.031 s and half MemAvailable named 3855768 KiB; no paid/GPU work. Final roundtrip canonical source CP. Entire actual training protocol frozen before data; no post-FIT edits, no evaluation data accessed.

This is a source-conditioned raw query language improvement, not answer correctness or proof of reasoning. Future independent transfer requested by parent, separate source-only seeds and no old validation reuse. Raw complete query likelihood includes STOP and latent segmentation marginal.

Artifacts:
- raw_query_gate.py, raw_query_gate_train.py (before-fit source).
- pretrain_native_query_gate_prereg_20261231.md and _control_20261231.json.
- pretrain_native_query_gate_actual_20261231.json (entire aggregate, includes actual CP base64).
- pretrain_native_query_gate_checkpoint_20261231.b64 (1142 B decoded).

