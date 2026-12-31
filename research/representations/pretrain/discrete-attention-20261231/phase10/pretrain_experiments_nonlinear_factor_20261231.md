# Learned nonlinear low-bit numerical operator cells with a factored odds head, natural raw text

**Outcome: a genuine small matched-wire likelihood improvement from learned persistent numerical memory, not yet a semantic/reasoning or full-cost win.** On independently reserved raw Project Gutenberg text: 13,885B nonlinear recurrent model 2.432811 bpb, same-head matched stateless 13,883B 2.443270, exact-cap suffix DP 13,885B 2.451973, conventional int8 GRU 13,743B 2.708472. However the matched-static gap comes solely from line-wrap CR prediction; non-CR/LF bytes are worse. Larger stateless MDL arm and large PPM-C reference are better. The state search is also much more expensive than the near-matched stateless fit. No claim of general language/reasoning breakthrough, no further tuning on this dev.

## Why this is a different mechanism

Previous real-text GF(2) observer appeared useful against weak base, but lost every strong same-size reference and had observed median forgetting3 bytes. Rather than accelerate that losing grammar, replace binary parity and exponential joint-state output lookup by **nonlinear independently learned operator cells + additive factored log-odds output**. This is an actual from-scratch discrete/low-bit architecture-selection experiment on fresh unmarked natural raw data. It uses an independently strong from-scratch classical local suffix model as its common base; it is not wholly a neural self-attention replacement, nor an external pretrained teacher.

For an unsigned b-bit state h and raw observed byte x, a learned default + sparse per-byte operator table chooses among hold, saturated increment/decrement, reset0/resetmax, reflection and floor-half. State update happens after the complete observed byte; output sees the pre-byte state. Width b=1..8 comes from one-byte native numerical representation. Readout v is one learned bit of h. Full odds at binary prefix-tree prediction event t are old base odds times 2^{Σ_j w_(c_t,j) v_(t,j)}, w∈{-1,0,1}, c=causal previous byte/BOS and already consumed candidate prefix. Positive dyadic base q/256 and integer exponent define an exact rational Bernoulli probability. Multiply across binary tree to give a proper complete next-byte law; no target list or future data. Storage sparse by selected (context,feature) rows instead of full Cartesian state table. Nonlinear updates can retain state indefinitely on some sequences; not assumed stationary LTI.

Given a proposed feature tape v and all other state/weights fixed, true loss change in row coefficient w is
  Δ(w)=Σ_t [log₂(1−p_t+p_t2^{w v_t})−y_t wv_t].
Rows independently optimize the two nonzero ternary values and absence. A 3-byte emission row is kept only for TRAIN gain>24 bits; feature/default/edit/readout/width/header cost also paid. Every tied opcode edit, width change or readout change regenerates the whole causal tape then reoptimizes actual complete likelihood. Exact vector comparison verifies candidate activation-plane cache hits; this is equality only on current TRAIN tape, not all-input predictive equivalence. After removing an old feature's current odds contribution, re-fit all its rows relative to remaining model and reapply candidate only if actual full objective+wire is strictly improved. Ordinary float64 log sums/choices, not rational certificates. General math identity, integer convex line search beyond ternary, and safe code-cost exclusion bound in separate `pretrain_experiments_factorized_odds_general_20261231.md` (critic PASS; scope of finite-domain approximation corrected). No global architecture optimum or automatic GPU claim.

Canonical birth prior is finite two-operator count and recency (every observed byte considered, plus global position, all b/readout bits), then local operation table edits among all seven finite primitives and precision/readout; no manually named delimiter, word, answer or formatting class. It learns operator assignments, state precision, readout, architecture count and output rows; does not discover an arbitrary new operation library or cross-state transition network. Feature search time cap from available active research resource. At least one local semantic edit selected. Prior art on quantized recurrent nets [Hubara](https://arxiv.org/abs/1609.07061), [Alternating Multi-bit Quantization for RNNs](https://arxiv.org/abs/1802.00150), selective recurrent SSM [Mamba](https://arxiv.org/abs/2312.00752), classical context trees; no novelty claim for logistic factorization, counters or coordinate descent.

## Prespecified independent natural data

Fresh [Project Gutenberg eBook1342](https://www.gutenberg.org/ebooks/1342), Jane Austen, Pride and Prejudice, raw cache URI https://www.gutenberg.org/cache/epub/1342/pg1342.txt. Actual exact source772479B SHA256 db9ada266958b1876bb95abedc2e9531813daafcb2ff9c6cf1218d1bfe856883. Raw TRAIN[0,262144), SHA 4b049f2276be5da70de3e9dcd4a90455537d06ba702b7537e539bee722ffbea4. Gap65,536B. DEV[327680,393216), SHA e93dd19c2fb57138eac6fae18e4f0ce9cc4dfb7bccd40b33e4c93f1202fc1fb3. Every arm same raw 4096B reset windows (compute batching convenience, not true document/paragraph boundaries), no cleaning/labels or teacher output. Dev frozen CP hashes recorded in prereg before access. Raw text includes Gutenberg markup/line wraps; the benchmark is neither broad natural-language evaluation nor a reasoning corpus. Remaining raw data unexamined, no final access.

## Frozen actual models and comparisons

Common baseline dyadic suffix-tree order<=5 sparse DP, exact penalized TRAIN solution within fixed q0/q1 at actual 8 bits/wire byte. Additional recurrent factors learned three independent cells, state precision sum19 bits:
1. b8, readout bit6; default increment; overrides raw10(LF) reset0, raw118 hold, raw128 decrement; 23 output rows.
2. b8, bit6; default increment; raw10 reset0, raw128 decrement; 17 rows.
3. b3, bit2; default increment; raw10 and32 reset0; 53 rows.
Total93 ternary output rows; exact incremental wire333B including all op/width/readout/rows and 10B wrapper. We did not handcode LF/space or raw128. The first two cells' full transition maps differ, so no all-input duplicate-state merge justified. The learned content is highly interpretable as approximate line-position and short delimiter distance, discovered by raw likelihood+wire.

| Model | Wire B | TRAIN raw bpb | DEV raw bpb |
|---|---:|---:|---:|
| Common dyadic order1 (pre-tree) | 2672 | (see result log) | 3.453803 |
| Common sparse suffix DP (MDL) | 13552 | 2.413198275 | 2.462244638 |
| **Nonlinear recurrent factorized state** | **13885** | **2.385013975** | **2.432811011** |
| **Same-head stateless factors, matched cap** | **13883** | **2.394537018** | **2.443270399** |
| Stateless factors (larger MDL) | 14338 | 2.376454485 | 2.424283422 |
| Same-base ordinary suffix DP, exact wire cap | 13885 | 2.403164595 | 2.451972807 |
| Conventional GRU, int8 exported, matched cap | 13743 | 2.652813336 | 2.708471985 |
| Frozen full PPM-C5, unmatched size | 1457048 | 1.462497 (in-sample) | 1.912058235 |

Stateless cap control uses identical factored odds architecture, common tree, ternary row code, constant or finite raw lag-bit/lag-equality proposals (lag1..5), exact row gains sorted under remaining actual wire cap, full replay objective for births/one-feature replacements/removals. Three learned features (lag2 bit6, lag3 bit6, lag4 equality32), 53/31/16 rows. This is matched CP-byte/time-budget, not matched live-state bits or exact FLOPs. It leaves2B unused due feature/row framing. Larger stateless arm chooses14 features, 14,338B, honest distinct MDL control.

Exact cap suffix DP at λ=7.814453125 produced actual 13,885B equal recurrent cap, TRAIN629975.17949 bits. Since it is λ-positive optimal penalized solution within fixed finite forest, a strictly lower TRAIN loss at smaller/equal size would contradict optimum; float objective arithmetic, no certified rounding. Thus raw learner625217.10339 TRAIN bits reduces loss by4758.0761 bits relative to the optimal fixed suffix representation at the same cap. Feasible λ bracket7.8125..7.814453125, cap hit; no arbitrary extra fit.

GRU hidden28, 13,594 int8 exported weights, scales and inferred97-entry byte alphabet included, CP13,743B; float32 training/activation/softmax, actual full train likelihood. 38 completed passes +28 minibatch updates (2460 total), 64-step TBPTT, standard Adam defaults. Same physical source and90s cap, not identical FLOPs/token exposure; from scratch, same earlier independently tested [GRU](https://arxiv.org/abs/1412.3555)/[Adam](https://arxiv.org/abs/1412.6980) reference. PPM-C5 [Moffat](https://cs.nyu.edu/~roweis/csc310-2006/extras/implementing_ppm.pdf) frozen normalized/exclusion reference much larger; no size-equivalent claim.

## Mechanism and honest generalization

Primary full DEV loss of recurrent159436.70244 bits, against:
- common tree161365.66463, gain1928.96218 bits, 1.1954% (333B incremental model);
- same-head same-cap static160122.16884, gain685.46639 bits, 0.4281%;
- same-wire suffix DP160692.48987, gain1255.78743 bits, 0.7815%;
- GRU177502.41998, gain18065.71754bits, 10.1777%;
- larger stateless158877.83836, recurrent loses558.86408 bits;
- full PPMC reference125308.64846 bits, recurrent loses substantially but CP 105× smaller.

Diagnostic fixed after observing TRAIN-selected raw LF-reset mechanism and before DEV; model unchanged, score entire raw stream. Target partition includes 62,942 other bytes +1,297 LF +1,297 CR. Gain of recurrent vs common is **745.626 bits other +0 LF +1183.336 CR** (61.34% formatting CR). Against matched stateless: **other −500.781 bits** (worse), LF zero, CR +1186.247 bits; full +685.466. Against exact-cap tree: other+73.285, LF zero, CR+1182.502. Thus learned long state predicts raw line wrapping, not demonstrated semantic long-range dependencies. These are conditional on observed target categories for external scoring only, not training masks or computational shortcuts.

Exact independent portable decoder validates SBF1 checkpoint, embeds SBT1 base, state/update and odds integer, all 256 byte probabilities exact rational normalized. Actual raw NLL from true exact mass for every byte; float log only. 16,384 exact probability cells per model (first64 histories, full256 distributions). Independent TRAIN replay agrees with compiled fit at ~5e−6 bits (float aggregation order), no refit. General deterministic-function composition SWAG gives exact shortest suffix mapping all possible state values to one under observed byte operators; monotone/antitone primitives imply endpoints equality iff constant. Not actual semantic dependency or all-input bound. First two cells each on DEV: 64,791 finite-sync positions, median33, mean34.312, max80 bytes observed,745 no synchronizing suffix (includes reset prefixes),74 of256 states actually visited. Third:65,466 finite, median3, mean3.739, max7,70 unsynced, all8 states visited. Mathematically first cell has unchanged transition on raw118 repeated, and second increment/decrement alternating can preserve distinct interior states indefinitely, so no finite universal suffix synchronization bound for them; third only increment saturating7/reset hence universal <=7. These are concrete state-memory properties, not proof of useful long reasoning.

## Full resource cost

One cloud CPU run, no GPU/paid allocation. Factor common tree/forest/tickets prepared from raw in3.671s (953,048 forest nodes incl roots); recurrent 90.0185s capped partial last search, 25,127 proposals, 6,394 exact TRAIN plane cache hits, 18,738 score evaluations incl saved/refits, 3,161,419,369 scored active bytes. Every proposal still charges full activation tape generation, other direct replays/prep; active-byte counter not all operations. Max plane cache payload165,511,168 bytes (does not include vectors/maps/odds/source or capacity overhead). Larger stateless16.0171s, 8415 proposals,300 cache hits,8264 evals,162,759,596 scored active byte events. Expanded wire suffix exact-cap9.6303s reused same forest,12 trial λ values. Combined native process wall119.433s and max child RSS318,756 KiB (aggregate all phases, cannot attribute per-backend). Strict matched stateless separately9.798s incl prep and actual final replay, peak49,036 KiB,6312 score evals,74,575,884 activebyte. GRU90.385s incl actual quantized TRAIN checks; peak32,688 KiB. PPM fit/serialization/training replay .184s from same source; huge wire.

Thus small recurrence improves matched-wire likelihood only after considerably more TRAIN search time. No established total cost-to-quality win; state-matched inference was not profiled. DEV standalone reference timings (Python Fraction full exact scoring; recurrent synchronization audit included; different implementation from GRU NumPy and C++ PPM) are not comparable performance claims. Exponential joint-state table avoided mathematically; rational denominators, per-feature update and current decoder representation are actual deployment costs. No measured GPU throughput/token/s.

## Artifact and reproduction

Artifacts: `pretrain_experiments_nonlinear_factor_prereg_20261231.md`, `pretrain_experiments_nonlinear_factor_result_20261231.json` (complete numeric trace, dev/partition/synchronization, train replay, hashes), `pretrain_experiments_nonlinear_factor_20261231.cpp` as factor.cpp, `pretrain_experiments_nonlinear_static_cap_20261231.cpp` as static_cap.cpp, `pretrain_experiments_nonlinear_factor_decoder_20261231.py` as factor_decoder.py, `pretrain_experiments_factorized_odds_general_20261231.md`. Reuse audited earlier `pretrain_experiments_numeric_natural_20261231.cpp` as numeric.cpp, `pretrain_experiments_numeric_controls_20261231.cpp` as controls.cpp, `pretrain_experiments_numeric_decoder_20261231.py` as decoder.py and `pretrain_experiments_numeric_gru_20261231.py` as gru.py. Two checkpoint JSON groups `pretrain_experiments_nonlinear_factor_checkpoints_1_20261231.json` and `_2_20261231.json`, each list (name,wire_bytes,sha256,encoding,blob gzip+base64). Decode actual CP bytes, compare uncompressed wire sizes. No raw corpus dump. PPM-C CP regenerated from raw TRAIN. All source/protocol/semantics checked independently.

```sh
curl -fL 'https://www.gutenberg.org/cache/epub/1342/pg1342.txt' -o original.txt
# Confirm published source hash first; if differs, this is not exact frozen replication.
dd if=original.txt of=train.bin bs=4096 count=64
dd if=original.txt of=dev.bin bs=4096 skip=80 count=16
sed 's/^int main(/int controls_main(/' controls.cpp > controls_lib.hpp
sed 's/^int main(/int factor_main(/' factor.cpp > factor_lib.hpp
g++ -std=c++20 -O3 -march=native factor.cpp -o factor
g++ -std=c++20 -O3 -march=native static_cap.cpp -o static_cap
g++ -std=c++20 -O3 -march=native controls.cpp -o controls
./factor train.bin checkpoint 90
cap=$(wc -c < checkpoint-recur.bin)
./static_cap train.bin checkpoint-base.bin checkpoint-tree-mdl.bin "$cap" 90 checkpoint-static-cap.bin
./controls ppmfit train.bin ppmc.bin
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python gru.py train train.bin "$cap" 90 gru.bin
# Exact reported quality uses supplied frozen checkpoints, not variable time-limited retraining:
python factor_decoder.py dev.bin checkpoint-base.bin checkpoint-tree-mdl.bin checkpoint-recur.bin checkpoint-static-cap.bin checkpoint-static.bin checkpoint-tree-cap.bin
./controls ppmeval dev.bin ppmc.bin
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python gru.py eval dev.bin gru.bin
```
Checkpoint hash matching and proper mass replay are deterministic for specified source and artifact. Hardware/time-limited training can select a different feasible final architecture; no exact hash replay claimed from wall-clock training alone.

**Decision:** lock this result and do not tune this corpus or count-cell grammar. Real low-bit state/operator/precision/readout learned and useful for long-format position, sparse factor head generalizes slightly at equal model size. But content-specific heldout gain against the closest stateless comparator fails, larger MDL and big PPM still stronger, training cost much higher. Next substantive work should learn input-dependent semantic representations and cross-state/memory interactions on a stronger true numerical backbone (not another scalar recency family), preserving the exact rational/true objective and resource-aware fallback. 
