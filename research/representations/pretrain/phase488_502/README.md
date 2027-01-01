# Learned variable-length content operations: source evidence and limitations

**Scope:** Official SQuAD TRAIN only (Phase428 source acquisition). This is a separate corpus from earlier PrOntoQA experiments. Frozen RNS6 checkpoints were built from source; no DEV/TEST was opened. The comparative diagnostic is not independent generalization. No GPU experiments or paid compute. Private raw examples, checkpoint bodies, per-example predictions, and input-code dictionaries are not included.

## Actual grouped source diagnostic

Phase477 froze the strongest NLL RNS6 and evaluated all 15,499 distinct question–response swap contrasts in 984 eligible source context groups. Original-associated pairs: 3,757/4,421 correct (84.98%); both-alternate pairs: 9,335/11,078 (84.27%); no ties. This is discrimination between two paired assignments within the same context, not free answer accuracy. Standalone source free exact MAP is 43/1,000 for this NLL model and 46/1,000 for the separate MAP-selected model. A same-group detached/direct comparator is not measured here. Complete diagnostic wall time 2,104.62 s CPU, named work 330,131,077: not an inference throughput claim.

## Changes of representation and controls

- Phase488: all 4,457,775 single distributional type reassignment candidates, 28 accepted disjoint class moves, exact directed paid auxiliary neighbor-code gain 2,484–2,503 bits; no semantic inference implied. Input-only learned type code.
- Phases489–493: complete fine and coarse endpoint type pair prior; 4,095,698 fine cells visited. No physically paid single query/content expert or global normalized type-pair factor admitted. Oracle MAP bounds are conditional on unchanged other branches, not an impossibility of learned attention.
- Phases491/494/497: raw fragment+delimiter/STOP causal input likelihood, all 111,318 observed events. Global type factor improved over global direct unigram when charging static code only, but full retained physical state cost did not pay. Frame-local direct unigram yields +28,179.3145 bits paid, zero retained inter-frame count state. Frame-local tree/distributional factors weaker. The strong local direct comparator must be retained; none of these input-only gains prove answer performance.
- Phases495/498/499: complete typed content signature prior, including arbitrary partial/empty spans. Free target-dependent weighting upper of 3,954.2137 source bits, MAP necessary upper 580/1,000 with fixed other branches. All 319 direct and 2,614 query-conditioned single signature experts fail full physical cost. These are fixed learned type-map/content-class constraints, not all representations.

## General all-span repeated content operation

Phase500 computes exact directed token count moments over every physically possible source span, including empty and incomplete first/last fragments. It decomposes each completed token into four disjoint cases: both cuts in a single body, a first suffix crossing a delimiter, a full internal body, or a last prefix. Forward/backward survival gives all expected counts in one contraction; independently check total expected count = prior span mass + continuation mass through every delimiter. Complete actual 1,000 frames, 39,298 active type entries, 3,624,399 within-body and 2,129,568 earlier-body visits, 22.364 s CPU. No answer-derived type detector and no quadratic scan over distant spans.

Phase501 ranks all 10,960 exposed signed neutral derivatives for positive tied type-count tickets and actual query-type presence gates. Ranking alone neither proves finite gain nor excludes other operations. The strongest signed/cost acquisition is global type 7 suppression (no positive context-target hit contains type 7). Phase502 computes the complete finite prior under the zero-ticket limiting law: raw gain [62.935531,62.936910] bits; minimum physical code 416 bits. Monotonicity gives this candidate's all-positive-rate paid upper zero. It does not exclude other types or linked/contextual operation representations.

## Reproduction

Run scripts against the exact retained source packet from the previous phases, not arbitrary substituted input. Phase491 acquisition writes directed private ratios; use Phase494 for its faster exact directed fit, not the legacy interrupted fitting loop. Native Phase489 C++ compile: `g++ -O3 -std=c++17 -shared -fPIC raw_endpoint_type_pairs.cpp -o libraw_endpoint_type_pairs.so`. Numerical intervals are directed (not fabricated probabilities), and raw data is not shipped here.

Next: contextual occurrence types and actual identity/binding, exact all-span ordered finite-state learners and stronger controls. The current result is a source-level operation representation/audit, not a general reasoning LM, a GPU speedup, or a 70B comparison.
