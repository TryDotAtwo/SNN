# Phase 46 — 100% exact official PCFG Productivity transfer, frozen once

## Result

On the official held-out **Productivity** split of PCFG SET, the learned deterministic nominal slice grammar produces **11,333 / 11,333 exact complete outputs**. Every raw input and every equality-canonicalized input is unique and novel against TRAIN; there are no input/output OOV rows. No test labels, function semantics, operator inventory, or supplied parse grammar were used to learn the model. This is synthetic paired-string compositional reasoning, not an unconditional natural-language LM or a claim of universal extrapolation.

| Frozen policy | Exact | Wrong | No prediction |
|---|---:|---:|---:|
| Raw literal lookup | 0 | 0 | 11333 |
| Equality-orbit lookup | 0 | 0 | 11333 |
| Orbit + copy-leaf lookup | 0 | 0 | 11333 |
| Copy-only | 0 | 0 | 11333 |
| Copy all mobile source atoms | 0 | 11333 | 0 |
| Exact orbit-nearest edit distance | 232 (2.047%) | 10367 | 734 |
| **Learned nominal slice grammar** | **11333 (100%)** | **0** | **0** |
| Nominal then nearest on abstention | 11333 | 0 | 0 |

The frozen grammar has **12 learned recursive rules**, 47,369 retained paid canonical literal pairs, and the learned mobile alphabet/copy primitive. Core learned operations include reverse, identity copy, cyclic shift, repeat, echo, swap endpoints, two argument orderings and argument removal; two additional compound patterns were also learned. These meanings are emergent from raw pairs; their source words were merely observed literal tokens. Do not attribute all correctness to rules alone: retained literals are paid and can be used as subqueries. No test input matches a literal orbit.

## Protocol and physical model

Official source: [Hupkes et al., JAIR 2020](https://jair.org/index.php/jair/article/view/11674), [repository Revision 4f75bdd...](https://github.com/i-machine-think/am-i-compositional/tree/4f75bdd78889150dd78e90bbb7ddec840204c159/data/pcfgset/productivity), MIT repository license. The published historical Transformer result is about 50±2% on Productivity (Table 1 of the final paper); that is context only, not a matched modern-model comparison or novelty claim.

Full TRAIN81,010 unique raw pairs, 531 raw token types, 520 support-eligible mobile atoms, 63,495 unique and consistent canonical pairs. Raw whitespace tokenization only. The adaptive compiler learns a candidate equality-orbit representation, paid all-mobile copy primitive, scoped child rebasing and shared clamped slice/reference programs. Candidate source patterns are minimum-width observed-child decompositions; exact witness refinement solves shared output templates; actual ordered insertion and complete TRAIN replay accept only strict paid code reduction. This is a heuristic finite architecture search, not global grammar optimality.

| Physical checkpoint | Raw bytes | Best actual lossless storage incl codec byte |
|---|---:|---:|
| Raw literal | 3670384 | 1824293 |
| Orbit + copy | 3519893 | 583297 |
| Learned NGP1 | 2824904 | 489145 |

NGP1 SHA256 `7b41586bf4e399d9937b7bbd51e896896ce665311c0e5fd30227d9273b419dcb`. [MODEL_DELTA.json](MODEL_DELTA.json) is a compact reconstruction record (14,615B) containing only the retained-entry mask and learned rule data; **not** standalone model bytes, requires the pinned TRAIN files, produces the exact SHA. [pcfg_reconstruct.py](pcfg_reconstruct.py) reconstructs checkpoint with no training or test; reproduction was actually verified. Raw data and literal-bearing full model not redistributed.

Resource history: original source menu run interrupted after up to ~11 min elapsed, exact CPU unknown, no accepted CP. Recovery uses exact cheaper source path when variable codes/count are one byte (proved source-cost equivalence and tested 200 controls). Full 63,495-parent menu10.812s, 13,926 groups; actual accepted recovery164.373s, 78 insertion trials, 84 exact witness solver calls, 12 accepted rules; peak314,808 KiB. A later user/runtime interruption left a verified CP; finalization was **verification-only**, no further search: all 81,010 raw and 63,495 canonical inputs exact, wire roundtrip,20.135s, peak456,652 KiB. Baseline prep17.569s; storage codec costs recorded in [storage.json](storage.json). No GPU used.

## Independent TEST, costs, and reproducibility

The complete held-out bodies were retrieved once only after independent final admission and manifest freeze. Pinned Git blobs:
- train.src 299b8b8b6cbaf9381ee5a8b5bb58ade3dfbaa5d1; train.tgt 7fa6c4001e2ec67631a475fa0052c276740be90e.
- test.src 1d467c344cc571e0ab3563646a57f5259617a647; test.tgt e934c5c2a5a5e9c5085b780c8202e418bb308964.
- test source SHA256 ba03bc5c468e955d537c06ca02c900c431a16f37b8b3f02e5eaa8a93434a3f73; target SHA256 55704b1e887ffeffb104fc1ba4bc44dd6b0e95e34a355bd07d86881fd226a254.

Both pre/post freeze manifest checks pass, as does independent critic aggregate/source audit. No retune or re-evaluation. Learned policy semantic comparison26.02155s for all 11,333 queries, 174,595 output symbols, max736; exact nearest58.16291s incl prep, whole evaluator RSS695,988 KiB. Lazy length/stream comparison is not LLM generation throughput; exact correct outputs iterated, shared within-panel cache; no GPU tok/s claim. Hybrid conservative full-nearest+nominal scan84.18446s; no fallback was actually required. Full ledger: [fit](fit.json), [eval](eval2.json), [storage](storage.json), [original freeze manifest](FROZEN.sha256). Source in phase44 and phase45; use matching source versions/hash manifest. Do not retune on this panel.

Next scientific direction: prove the learned operators against the documented grammar on arbitrary permissible inputs, and transfer operation induction to proper unsegmented causal learning. The empirical perfect result is not evidence of 70B-level general intelligence.
