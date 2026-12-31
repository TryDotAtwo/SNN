# Phase 122: exact discrete causal learning, task-free bAbI, and general memory limits

This phase asks whether one can jointly learn a compact causal operation and memory library from raw source, rather than supply a task label, exact supporting facts, or a fixed answer-generating program. It also compares with strong conditional QA controls. It does not establish equivalence to a general-purpose large language model, a 70B transformer, or GPU acceleration.

## Source and contract

The accessible mirror of the historical Weston et al. bAbI v1.2 English 1k archive was used (CC BY 3.0; the author's direct URL was unavailable, so independent byte-identity to the original distribution is not claimed). All 20 tasks, 20,000 training queries, 6,267 original story groups, 2,655,780 raw bytes. Original task IDs, numbered lines and supporting-fact IDs are not learner inputs. Story boundaries and the public raw TAB-answer-LF framing are supplied. The test bodies remain unopened during source learning. The exact source hash and archive attribution are recorded in `phase122_babi_protocol.md`.

Primary evaluation: facts-only prompt, free bytewise greedy answer through LF, no gold answer length, 20 byte horizon derived solely from source. Secondary: genuine sequential stories with model's own generated earlier answers, no repair. Same actual frozen models, prescribed resource limits and explicit failed/refused rows. Deterministic identical-prompt ambiguity is separately evaluated only after prediction freezing; no official rows are excluded.

## Actual source results

| Arm | Portable checkpoint (B) | Actual source evidence | Wall seconds |
|---|---:|---|---:|
| FNG2 | 21,108 | Native full-source NLL interval 885040.9898–885041.6230 bits; answer-only numeric NLL 47025.035 bits | 7.176 fit + 4.403 calibration + 0.180 exact receipt |
| KWR1 v2 | 21,319 | 3 accepted coupled write/read modules; raw 2182.900631 bits gain and paid 494.900631 bits lower after the full 1688 bit physical increment | 30.032 |
| KCP1 | 21,319 (unchanged) | 67,215 generated program prefixes, 67,009 safely upper-pruned, 364 popped, 8 terminal scalar offers; structural frontier complete, residual scalar upper 1124.699 bits unresolved, no strict acceptance | 46.065 |
| KEL1 | 21,319 (unchanged) | 1,045 live write gates, negative first-order all-use derivative, positive global upper still leaves multi-skip alternative unresolved | 2.190 |
| ARQ1 | 424,670 | story-disjoint source validation 1476/2051 (71.96%); partial offered calibration menu, complete chosen all-source refit | 607.304 |
| MNQ1 | 336,027 | joint FP32 MemN2N, 3 tied hops, width 50, 2 CPU threads, source validation 1631/2051 (79.52%); complete selected 21-epoch all-source refit | 922.011 |
| KRL1 | 21,319 (unchanged) | 1,152 processed shapes, 144,951 renderer proposals, 353 safe all-rate exclusions; constant control complete, relational frontier unresolved, no strict acceptance | 1,200.015 + initial .434 |

Source validation is not independent test performance. Refusals and unfinished alternatives are named rather than converted into a proof of nonexistence. Source MDL is not answer accuracy: on the observed FNG source-answer histories, a rigorous 58,282 bit opportunity ceiling excludes repayment of any incremental checkpoint of 7,286 bytes or more even under a perfect conditional answer law. That ceiling is specific to that baseline and history contract, not a universal rejection of larger models or their quality. ARQ and MNQ are meaningful quality comparators, not strong raw-compression claims.

KCP timing shows why GPU score batching was not used: 14.670 s schema preparation and 18.530 s reverse index comprise 72.1% of total 46.065 s; the entire remaining search only 10.732 s. Even zero-cost scoring could not justify a new paid GPU run here. Full cost includes compilation, data movement, state, actual checkpoint and the quality target.

## General results, independent of the particular bAbI fixture

- `attention_memory_bridge.md`: sharp robust logit-range lower bound for direct softmax last-write ports; exact rounded integer attention construction and observer-preserving substitution by live indexed memory. Bounds are not universal transformer lower bounds.
- `positional_group_bits.md`: for exact future-observable rational group-action memory with legal inverse actions and insertion probes, logarithmic physical state iff finite observable rational rank and all group elements quasi-unipotent. Finite-rank non-quasi-unipotent branch needs linear bits; constructive trace quotient selector, and separate bounded orthogonal approximation with controlled error. Scope is exact/approximate observer, not natural language quality.
- `joint_library_certificate.md` and `dynamic_dag_all_use.md`: shared-code weighted saturation closure bounds, exact positive-ratio scalar solver, and dynamic all-use tied edits using response transcript certificates, implicit product-domain cylinders, and complete local guarded factor diagrams. Global joint optimization and minimal certificates are hard in general; no guarantee of cheap universal search. Actual route costs determine whether to compile/replay.
- `observed_write_identification.md`, `observed_effect_moment_bound.md`: observable stochastic write identifiability, shared coin dependency moment bounds, and why negative local derivative does not exclude global improvement.
- `raw_predictive_support.md`, `raw_policy_transfer.md`, `raw_predictive_gain.md`: prediction and operation support, statistical learnability/rare-context obstruction, controlled-query confounding and partial identification, and proper code-weighted predictable expected raw gain. Natural observational prediction is not automatically intervention accuracy.
- `adaptive_gpu_training.md`, `fullcost_matched_pretrain.md`: exact sparse/dense integer score reductions, adaptive causal index, and matched end-to-end cost criteria. No GPU speed claim.

All general theorems and source-only implementations were independently audited within the stated hypotheses. Source/aggregate results only are distributed; no raw corpus, test prompts, labels, generated outputs, or learned lexical checkpoints are included. Reproduction requires independently obtaining the attributed source, compiling native code and executing the documented freeze contract. The illustrative small controls are not natural language benchmarks.

## Independent prospective result

Four distinct source checkpoints frozen before test extraction, model freeze SHA `62849af5ae3ade464b57438f19ec1db93cd144c953aabd07e1cc8a1ce9b1801c`. All eight actual prediction files and receipts frozen before gold decoding, SHA `c5a674f6db22db6c06e9dbc358902ff5bb61c53da4c70b4ba1d54c2beaa937af`. Both modes evaluated every test query, 20 tasks with 1,000 queries each.

| Frozen arm | Correct / 20,000 | Exact accuracy | Tasks with error >5% | Fresh wall s | Free-sequential wall s |
|---|---:|---:|---:|---:|---:|
| FNG2 | 6,753 | 33.765% | 20 | 1.910 | 1.948 |
| KWR1 v2 | 6,864 | 34.320% | 20 | 222.054 | 143.101 |
| ARQ1 | 13,641 | 68.205% | 17 | 22.538 | 21.865 |
| MNQ1 | 15,651 | 78.255% | 15 | 30.259 | 23.366 |

Both fresh and free-sequential modes gave the same aggregate and per-task correctness for each arm; this does not claim byte-identical predictions between modes. No refusal or missing answer. The learned 211-byte KWR extension improves only task 4, by 111 answers; all other task exact counts are unchanged. The improvement is 0.555 percentage points averaged over all tasks, at much slower reference CPU inference. KCP, KEL and KRL produced no distinct source checkpoint and are not duplicate test arms. No post-test tuning.

Evaluator-only audit: 18,745 unique test prompt bytes, 899 duplicate groups and 2,154 rows in those groups; **zero conflicting-label groups**, zero gold answers beyond the fixed horizon; fresh deterministic interface ceiling 20,000/20,000. 273 test rows have exact identical source prompt and label. No exclusions. Thus the large performance gap cannot be attributed to this exact-prompt ambiguity or the 20-byte generation cap. All per-task aggregates and run hashes are in the JSON reports.

**Decision:** the compact exact rule learner is not competitive in this conditional reasoning assay, despite positive paid source compression. Small physical code and raw likelihood are insufficient to establish answer quality. The next direction is native predictive-state operation synthesis with shared causal maps learned from ordinary raw sequences, exact all-use counterfactual evaluation, and comparison at matched quality/full cost, not more bAbI-specific rule templates or reuse of the heldout results.

Run times are actual same-cloud reference CPU inference, including setup, not optimized hardware throughput; neither 70B quality nor 10k tokens/s is established. No GPU spend.
