# Independent prospective Retrosheet 2023 causal raw-field language model audit (once-only)

## Data/protocol/provenance
The frozen model was fitted only on a predeclared 2022 panel, selected one complete game per regular-season home-team event-file member by lowest SHA256(raw game ID), no sport-specific input features or target labels. Independent evaluation of 2023 was authorized once after exact checkpoint freeze. Official source https://www.retrosheet.org/game.htm and specification https://www.retrosheet.org/eventfile.htm; usage terms and mandatory prominent attribution notice at https://www.retrosheet.org/gamenew.htm . Retrosheet permits data use with its notice; any published package must reproduce the official notice. No raw records, names, selected game identifiers or sports outcome predictions published. Annual archives mutable, exact content hashes below, not assumed historical vintage.

- 2022 official 2022eve.zip (2,499,078 B), SHA256 6c8adaf2f318a29dca90ca62caf34ad6801ea9e26826038b4aa6f4d2b51e2878 verified before opening new data; 30 of 2,430 games, 149,052 B; length-prefixed uint64 LE doc panel SHA f000e5bfc6777b2226308c52a85c4894821438940030a0dfcec8d9b51499c78e. Fit complete-field vocabulary 3,571 raw spellings reconstructed from this source only for heldout evaluator strata, not a new fit.
- 2023 official 2023eve.zip (2,534,052 B), SHA256 6ff4b1205fc3a613afb311b76251384ca3d6a8266ea9d2593448a7222b97ebbe; 30 members, each 81 games, same deterministic panel 30 of 2,430; 152,174 raw B, 28,722 complete raw fields, no preamble/censored field in these selected docs. Panel SHA 21c69f7868da5198fbdd2476596fe0f6189fb5cb422ccc225adb410cb5fe78ae. No refitting or outcome-dependent changes.
- Frozen common OB1 84,623 B SHA 12a7872f09d88ab9637b0a79f22729b85e2f1dbdecdc6ae3480afd6fc8128d1b. Unkeyed lexical RO1 75 B, 12 rows SHA 0ec196b3cfa0c461cb4e2072653a3498a052cbc77e61fde90eaaa14f2106df0e; full keyed RO1 91 B, 13 rows SHA 4d86736e7224a45fc9d6a0a18c854e96aef7ac983ec745f9e8761905c6f51789. Exact hashes restored from frozen notes and verified before any 2023 access. Model source digests included in aggregate. Actual total bytes84,698/84,714; same available one-source-per-context selector, identical code-price/gate menu, **not literally equal selected instruction count**. Strong matched counterfactual removes key while retaining full selected context, source type/column, gate and availability.

## Exact proper law / independent implementation check
Causal raw comma/LF slices, not semantically parsed CSV. Separator44 was learned on TRAIN; all CR/quotes retained. Shared frozen WB4 byte law plus causal online field histogram posterior mixture, reset at doc. For any complete field w and observed delim d, B(w,d|h)=B(w,D|h)B(d|h+w,d∈D). Native v transfers λ to the same causal delimiter-conditional law after exact previous raw string v. Relative gain for complete field is (1−λ)+λ1[w=v]/B(w,D|h), for censored final u (1−λ)+λ1[u prefix v]/B(u|h). No unknown marker peek; history and object keys written only at completed prefix/record. Unavailable source means λ0, empty field valid. Whole-doc posterior base history updated from actual raw bytes independent of overlay, same proper base law for both models. Fit uses ordinary floating log/rate score, not interval-certified optimization; evaluation float NLL of proper model, not an arbitrary exact arithmetic claim.

Independent pure toy complete/censored raw strings (including empty fields) checked event probabilities against bytewise deployment for both restored RO1 arms. Prespecified first member 5,014 raw B also replayed as true 256-byte conditional vector for base, lexical, full and remove-key. All probabilities >0; max norm error 1.4433e−15, max event-vs-byte total log discrepancy 5.821e−11 nat. This validates actual deployed normalized law, not free-generated text correctness or speed.

## Actual external aggregate
| Frozen model | Raw bpb | NLL nats | Actual CP bytes |
|---|---:|---:|---:|
| WB4 + causal universal histogram mix | 1.5127480006 | 159563.114668 | 84623 |
| lexical/unkeyed | 1.4188727364 | 149661.247648 | 84698 |
| content-address keyed | 1.4103948176 | 148767.005421 | 84714 |

Primary full improvement over lexical +894.242227 nat; after incremental16 wire B +805.519388 nat. All 30 docs positive, zero losses/ties, median20.662389 nat (not iid significance claim). Same-wake, same-full-selector remove-key ablation loses3480.203875 nat. This establishes benefit from actual content-dependent addressing, not arbitrary semantic reasoning.

Predeclared field offer matches (not greedy output):
- Across all 28,722 instances control6957, keyed7042, remove-key6327.
- Of 5,183 live keyed reads (all opcode3 latest, no modal), control2564, keyed2851, remove-key2136. Age since source record 4,206 age0, 656 age1, 321 age≥2 (maximum148). No correct-by-age aggregate, so cannot separately claim verified long-distance accuracy.
- 757 live cases where key identity changes proposal vs matched remove-key; control630, keyed715, remove-key0. Gains1796.874/2388.065/−1092.139 nat respectively. Difference exactly 3,480.204 nat of ablation.
- 292 where actual keyed model proposes distinct result vs independently fitted lexical control (includes absent lexical); control0, keyed287, remove-key202, full −control gain613.674 nat.
- 901 source offers absent from FIT complete-field vocabulary; matches143/159/39. All3,890 observed novel fields: 168/184/64 matches. Novel spelling is within-doc retrieval from observed history, not generation of an unseen string from nothing.
- Raw WB-only NLL164534.346, hist-only161108.652; common universal mix stronger than both.

Wall CPU 41.5219s incl sources/verification and one combined evaluation; actual evaluation+first-doc bytewise controls6.0067s, peak55,912KiB. Not isolated training/inference throughput or GPU. Aggregate and runner pretrain_critic_record_result_20261231.json and pretrain_critic_record_eval_20261231.py. Agent original protocol pretrain_record_objects.md and frozen source/base/model modules as in result source hashes.

## Conclusion
PASS as modest but real raw language generalization of learned keyed causal memory to a fresh season panel under same proper background and strong lexical comparator, including exact same-wake removal intervention. Predominantly recent source records; no broad proof it reasons over games, no prediction of sports outcomes, no universal LLM superiority or GPU claim. One selected game/team, within-domain regular format and mutable source, not general text. Retain frozen result and no adaptation to this test.
