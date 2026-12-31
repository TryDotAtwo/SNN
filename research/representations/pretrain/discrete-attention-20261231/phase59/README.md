# Phase 59 — a raw learned source-copy operation transfers; two endpoint architectures are excluded

## Actual independent result, not an answer-reasoning claim

PrOntoQA v1, original official Apache-2.0 generator commit
`066f73fc70bfaa92ed2476fd3c41b4951ad6e63a`, Saparov & He,
[Language Models Are Greedy Reasoners](https://arxiv.org/abs/2210.01240).
The generator is external; no generator code, corpus examples, proof labels,
or private per-example ledgers are redistributed here.

Train: 1000 generated examples, CLI hop1/2, independent fixed seeds,
320299 decoded source+query bytes, 31723 query bytes. Query predictors use
**only raw source/query strings**, not the answer or generator grammar.
Frame boundaries supplied; this is conditional raw sequence pretraining,
not unsupervised general causal pretraining from an unsegmented corpus.
Each model emits an explicit proper STOP, all positive literal support.

- QCT1: strong source-free suffix context tree over bytes and STOP;
  all observed suffix lengths, exact directed paid tree pruning,
  positive add-one categorical rows, actual 1107-byte checkpoint.
  TRAIN NLL 41246.20 bits, total paid 50102.20.
- QCP1: source-independent shared positive literal byte histogram plus
  learned source interval-copy process; raw query NLL 83175.82 vs a
  weak iid baseline 139438.20. Its 44-byte model **loses** to QCT1 paid;
  not a strong raw pretraining win by itself.
- QCC1: same frozen QCT1 context tree, learns one global copy gate and
  source-interval support length. STOP probability remains QCT1's;
  literal tokens get gate a/(a+b); copy gets the complementary fraction
  of non-STOP mass and picks any source interval uniformly up to K.
  Empty source falls back exactly to QCT1. Final K=19, tickets 121:7.
  Shared gate changes touch all latent segmentations and all utterances.
  EM/FP proposes, exact integer chart and directed actual full objective
  accept strict improvement; no gradient descent.
  +9 checkpoint bytes (1116 total), TRAIN NLL 31116.72–31116.80,
  paid gain 10057.418945–10057.495178 bits, wall17.333s with prep.
  Search incomplete: 42 K offered, 1 ranked K tried, 28 exact replays,
  2 EM rounds; no global K or continuous optimum claim.

Frozen independent **source/query-only validation**, new seed domain,
500 CLI hop3 +500 hop4, 399601 decoded source+query bytes, 31988 query
bytes; both checkpoints and listed evaluator files frozen before data.
No answer fields extracted and no semantic test performed. No retuning
these checkpoints after validation.
- QCT NLL 42374.275024–42374.353363 bits.
- QCC NLL 31788.937012–31789.013000 bits.
- Exact rational directed **paid gain 10513.300583–10513.377228 bits** after
  the 9-byte fee: raw reduction 24.98035–24.98076%.
- Exact inference on CPU: baseline .006731s vs copy .227280s after shared
  .882747s source/context preparation, full evaluator 3.762s, peak 62576KiB.
  This is a real conditional raw-likelihood transfer but **slower**
  inference, not a speed or solved reasoning claim. No GPU, no rented
  compute, no comparison to a 70B transformer.

Reproduction: obtain original pinned generator, use its CLI with
`--model-name json --model-size dummy --few-shot-examples 0 --ordering random
--ontology fictional --num-trials 500 --repetitions-per-test 1
--min-hops H --max-hops H --seed S`.
Train and validation seeds are in the manifests and derived by
`prepare_prontoqa_query.py`. That script reproduces the exact envelope
SHA values (including TRAIN answer hash). Invoke with generator directory,
TRAIN or RAW_QUERY_VALIDATION mode, output prefix. Do not publish generated
raw files. Source-only input models do not accept answers as an input.
The `prontoqa_query_learned_checkpoints.json` contains actual learned
portable model hex, not a saved copy of any task examples. Decode hex into
the named .bin files. The frozen evaluator compares them without fitting.
Python NumPy/SciPy needed for proposals/relaxation; exact likelihood uses
integer products and directed log factors. All fraction endpoints in the
frozen validation result are exact.

## Actual negative controls and a general exclusion

Strong conditional answer controls on the original TRAIN 1000 only:
decoded raw source/query; 470/530 opaque binary labels. RAL1 all 3648
single unit log2 updates to 912 byte unigram/bigram presence/count
features: no paid acceptance. RSS1 arbitrary binary substring presence
(all lengths, exact document support quotient), all 30514 nontrivial
masks: no paid split, even arbitrary continuous rows and minimal physical
fee maximum gain upper −33.25058 bits. Cross-field arbitrary lengths and
all observed thresholds of query-span source occurrence/hit/max summaries:
1525 masks, continuous upper maximum −11.23718 bits. These exclude only
the stated single-predicate/coordinate classes, not joint interactions.
Initial base64-transport experiment was caught independently and excluded.
Correct actual decoder hashes match 320299 raw bytes. Prior finite support
21B; no reserve for unseen labels, OOV likelihood zero.

Strong feasible proper OFF1 20B raw output with empirical atom counts
plus a geometric raw string reserve; paid NLL1158.84356274166 (directed).
Architecture agent independently proved using exact tangent and actual
minimum wire that fixed uniform query endpoints with any identity-chain
source graph/edge weights, any continuation strength and any two-row
answer readout cannot beat OFF1: at least84.8369bits worse. More exact
oriented continuous relaxation by root (standalone scripts) gives lower
raw NLL948.34417 even granting arbitrary independently chosen hit values
within each document's exact attainable interval, arbitrary continuous
binary rows and no raw reserve. Even min42B graph CP gives paid
1284.34417 > OFF1. The 36-merge token model minimum152B already exceeds
the OFF1 paid objective even with impossible zero loss.
Global no-identity redraw control not excluded by the tangent; 356 of
41,760,252 legal gap spellings survived the safe support bound; no
candidate result completed, remaining global control unresolved.

Learned-copy posterior is a different mechanism. For exact same-segmentation
first/last copied span law, no-copy explicit failure, one-copy diagonal
(same spelling) and distinct arcs factored by middle boundary transfer:
`J = diag(single) + sum_{j<=k} A_j T_jk B_k^T` divided by exact total.
No independent marginal product assumption. QCP (weak query model) almost
always copies multiple pieces, so its arbitrary graph interval does not
exclude graph learning. QCC strong context model copies at least once
with posterior mean .97914869, multiple .23239248, same-spelling diagonal
.74675651; many copied spans are phrases, not two object names.
Even relaxing *all* graph hit probabilities per-document to [diagonal,
any-copy] and all continuous two answer rows, the exact oriented tangent
dual gives minimum NLL825.987842597. With shared QCC common in both joint
query+answer arms (charged once in each), even min42B head > OFF1 by
3.14428bits, or min45B explicit-cue head > OFF1 by27.14428bits. Thus
first/last copied-segment architecture excluded in this physical code,
not all learned endpoint priors. Need nested object references, latent
mark/role law or a richer properly paid semantic readout; no answer
heldout generated. Actual source-only independent validation is distinct.

## Exact shared categorical-law native execution (constructed control)
Dictionary-aware native integer compositional chart on existing BCD
constructed source control: same 884B portable checkpoint, 193 descriptors,
same exact law/MAP/score changes, plan 271 pair refs reduced to 7 disjoint
contractions per split. Actual full useful CPU .44596→.09102s (4.90x),
packet40992→9024B; shared FP inside/outside proposal .91349→.02314s
with expected count3815 and numerical diagnostic max error1.14e−13.
FP never accepts a model; exact integer full score does. No raw corpus,
quality or GPU throughput inference from this constructed control.
See native source/result and prior phase58 composition ABI; phase57
context-tree code supplies shared codec dependencies. Independent review
passed math/source, and guard patch prevents stale candidate export.

All experiments use physical code size and actual paid likelihood, not
target score tuning. Negative results are retained alongside positive
ones. The much stronger end-to-end language/reasoning and GPU objectives
are open.

## Higher-order lexical control: exact all-pairs exclusion on TRAIN
RBP/RBD physically priced raw binary predicate/signature blocks, arbitrary
categorical rows and optional shared row dictionary, all 30,514 nontrivial
raw substring support masks. Exact branch-and-bound with Fréchet/entropy
convex corner bounds plus well-scoped same-TRAIN partition dominance covers
all 465,536,841 unordered two-predicate combinations; K=1 and K=2 complete
with no positive continuous paid upper, zero admitted row block fits.
K=3 search unresolved: 1,714,376 nodes popped and 1,232,857 pending; K3..38
unresolved global upper861.557 bits. No higher-order impossibility claim.
Retained finite-label prior21B, NLL997.40136–997.40231, paid1165.40136–
1165.40231 (proper OFF1 still better). One original TRAIN fit, observed
129.8197s including teardown/reporting vs129.031s soft search cap, hard
address-space cap3,950,352,384B, peak1,400,636KiB. No new answer data/Test.
The preregistered source and aggregate result are included; source-only
follow-on pruning theorem not used in this run.
