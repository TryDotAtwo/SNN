# Phase 125 — inverse causal program invention over the stronger DGR model

We use the identical WikiText-2 raw-v1 training byte sequence and reset geometry as [Phase 123](https://github.com/TryDotAtwo/SNN/tree/8398927c18fdf4446a323b3f9b5ebfafedfbf4fb/research/representations/pretrain/phase123_predictive_state_wikitext), but freeze its stronger independently trained DGR1 copy provider (231,010 bytes, about 958 paid source bits over the earlier FNG). No official validation/test is accessed. We do not repeat the weak Phase 124 composition search.

## Method

The new source proposal creates typed operations from causal capture values, inverse semantic constraints and observed continuation likelihood, rather than enumerating the previous expression tree grammar. Actual variable-argument operation and physical RBP1 code determine the fee. The source may use future observed symbols to compute training reward, never as causal model arguments. Coupled state dependence is represented separately; for independent new state, the frozen observation-driven DGR conditional law need not be copied or recomputed for each candidate. The final candidate must decode canonically and reproduce the actual complete private-state recurrence on the exact same directed old-law packet. Old-trajectory residual is only a proposal unless coalescence or an actual causal fragment/controller contract certifies it. This is not guaranteed global program synthesis or generalization.

## Actual outcome

- Native one-call directed DGR target ledger completed on **10,914,845 bytes, 629 documents**. Actual wall 54.6802165 s, native 51.5764202 s, observing 45.0753441 s, log prefix 3.0908576 s. All requested, written and committed rows equal N; document count 629; both completion reason fields zero. Target output 349,275,040 bytes plus prefix 87,318,768 bytes. Max sampled address-space 915,378,176 bytes under 4,175,609,856-byte hard AS cap. Source observed-target export is not generation throughput or a full-distribution benchmark.
- Complete fit wall 1,145.3554761 s, peak process RSS 882,712 KiB. **Resource partial witness discovery, no accepted or proposed positive checkpoint.** Exact frozen DGR remains the output. The fitter stopped to preserve its measured replay reservation. It visited 17,094 routes, 17,093 complete route profiles, 3,707 witness shapes and 3,672 structural specifications. Best visited profile and direct control lower bounds remain zero; unvisited candidates are unresolved, not excluded. Global safe upper approximately 21.716 million raw paid bits is loose.
- Named work 3,728,814,577, of which 3,582,875,016 (96.09%) is `inverse_actual_prefix_join`. These are counted units, not wall-time proportions. Thus the strong baseline and cheap shared observer did not make the offered inverse cursor synthesis effective in this actual run. The bottleneck is candidate witness acquisition, not native teacher export.

**Decision:** do not repeat this cursor family simply to widen its menu. Pursue the qualitatively different causal innovation/recurrence method with a proper probability readout and full measured cost. No held-out evaluation is justified by the unchanged checkpoint. No GPU or Vast rental was used.

## Reproducibility

Same source/CP hashes in the whitelisted `actual_source_aggregate.json`. Only source and aggregate counters are published, not source text, learned lexical checkpoints, per-position probability packets, raw route values or proposed predictions. Unchanged dependencies are in Phase 123 and [Phase 124](https://github.com/TryDotAtwo/SNN/tree/3f8f9f1714d031d3823a99d2829b874ec2bf42ff/research/representations/pretrain/phase124_structured_capture_wikitext); this directory supplies the changed Python closure and native ledger source. The actual default run did not enable `--refine`, `--keyed`, a route limit or an extra CP cap.

```sh
g++ -O3 -std=c++17 -shared -fPIC dgr_target_ledger.cpp -o libdgr_target_ledger.so -lgmpxx -lgmp
env PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python phase125_dgr_residual_fit.py --raw phase123_wikitext_train.raw --metadata phase123_wikitext_train_meta.json --old phase123_wikitext_dgr.bin --out phase125_wikitext_residual --lib ./libdgr_target_ledger.so --seconds 1200 --as-limit 4175609856
```

The result does not establish superiority over neural sequence models (including 70B Transformers), reasoning quality or fast generation. The independent DGR target ledger does establish a concrete efficient shared source-observer interface.
