# Independent frozen GSM8K arithmetic evaluation, 31 Dec 2026
## Decision and provenance
All four checkpoints and the evaluator/decoder policy were frozen before the parent explicitly authorized original official TEST. Single test session, no refit, no model choices afterward. Source original public OpenAI grade-school-math commit 3101c7d5072418e28b9008a6636bde82a006892c, MIT (source and license links in pretrain_critic_gsm8k_eval_20261231.md). Pinned TEST downloaded from official raw GitHub: 1,319 JSONL rows, 749,738 file bytes, SHA256 3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14. Raw model rendering exactly Q + LF + authored answer, 704,499 bytes; no artificial hidden prompts. All 4,282 calculation annotation bodies were independently parsed and verified by the exact evaluator grammar (+,-,*,/, unary signs, decimal/parentheses); no excluded/mismatching cases. TRAIN-only cap answer 1,228 raw bytes and annotation RHS + close 12 bytes. All test annotations scored, all 1,319 full question prompts genuinely generated freely up to declared cap/stop. 
- Common GBG1 WB4 gzip checkpoint 870,927 B, SHA c4ba8535702c331ab7dbe202fe61b33a09fd5db6df72a1def867461e6d55573c.
- OFF no extra module.
- Strong control2 GRA1 2,135 B, SHA 840f25308d49f2cb31029c158e1005bac10d174470cf9e94b7338ad816b51690, includes literal, exact tuple lookup, plain operand copy and order-dependent min/max proposals. Greedy candidate union of prior control/joint noncomputed and 7 actual arithmetic trigger-specific alternatives, no global control optimum; final hash equals older control. No arithmetic result computation.
- Joint binary GRA1 1,293 B, SHA 3d394007e7eb936612f29f12d1a24373f6523c152aba11d97b905ee4ec322b4f. 7 truly computing rules for existing native +,-,*,/ and orientations, other rules copy/order selection/constant.
- Composed GRC1 54 B additional, SHA 29b65dda6cd8a7b1a1939ab89a07b8b32ea620d6cfe8a56d175b18ce3dfd82ac. Raw-consecutive learned aliases maximal chain with learned precedence (plus/minus lower, multiply/divide higher, left associative among standard learned symbols); fit used actual whole TRAIN likelihood, no gold marker/op map or known symbolic precedence. Parentheses/unrecognized gaps can break chains; not general symbolic interpreter. Native arithmetic primitives/unsigned decimal lexer are explicit supplied inductive bias; associations, triggers, gates and precedence learned. The corpus creators inserted calculator annotations, thus **supervision by text**, not unannotated reasoning discovery.

## Returned evidence
| Frozen arm | Total CP B | All raw bits/byte | Annotation RHS+>> bits (18,511 bytes) | Free conditional exact raw | Free conditional exact value | Full Q-only strict final correct |
|---|---:|---:|---:|---:|---:|---:|
| OFF | 870,927 | 1.9965062 | 32,633.7821 | 718/4,282 | 739/4,282 | 0/1,319 |
| control2 | 873,062 | 1.9275457 | 30,255.4434 | 1,181/4,282 | 1,215/4,282 | 0/1,319 |
| joint binary | 872,220 | 1.9067877 | 11,210.7990 | 3,478/4,282 | 3,591/4,282 | 0/1,319 |
| composed | 872,274 | 1.8999046 | 6,722.1713 | 3,905/4,282 | **4,035/4,282** | 0/1,319 |

Conditional exact value (requires own generated complete '>>', then exact rational interpretation) = approximately 17.26%, 28.37%, 83.86%, 94.23% respectively. The raw teacher-forced prefix given to the model contains the author's complete preceding reasoning **and the chosen arithmetic expression through '='**, never RHS or target length. This is real conditional execution/formatting generalization, not question-only word problem solving. Root's native proposal exact at a fresh arithmetic trigger and g>=1/2 (guarantees greedy follows the complete pending atom prefix, not necessarily remaining delimiter): 3,417 joint, 3,844 composed. Actual fresh true-arithmetic activations 4,001/4,002 respectively. Free conditional numeric termination count 4,230 OFF/control and 4,242 joint/composed. Q-only generation actually performed for all 1,319 in all arms: 1,619,732 generated raw bytes per arm, all reach 1,228-byte cap. Original weak first-####-number regex yields 1/1,319 correct and 41 valid marker strings in every arm; strict generated complete final numeric line 0 valid, 0 correct. All question-only aggregate numbers identical, no complete answers. No model solved GSM8K through autonomous reasoning; do not compare conditional result to full problem benchmark accuracy or 70B models.

### Model-neutral predeclared novelty/depth strata, exact value generation
| Stratum | N | OFF | control2 | joint binary | composed |
|---|---:|---:|---:|---:|---:|
| Complete raw RHS spelling absent from entire raw FIT docs and causal prefix | 86 | 0 | 0 | 65 | 81 |
| Novel exact expression + value absent FIT annotations and prior numeric lexical value | 120 | 0 | 0 | 93 | 110 |
| New operand tuple conditional on shape and no prior raw RHS substring | 1,159 | 14 | 14 | 745 | 1,071 |
| Novel exact expression tree | 1,360 | 15 | 16 | 864 | 1,229 |
| RHS substring absent entire causal prefix | 3,363 | 497 | 877 | 2,831 | 3,219 |
| Value unseen among FIT annotations | 127 | 0 | 0 | 98 | 116 |
| Depth 0 | 71 | 48 | 53 | 53 | 53 |
| Depth 1 | 3,650 | 679 | 1,150 | 3,529 | 3,529 |
| Depth 2 | 493 | 12 | 12 | 9 | 390 |
| Depth 3 | 54 | 0 | 0 | 0 | 49 |
| Depth 4 | 13 | 0 | 0 | 0 | 13 |
| Depth 8 | 1 | 0 | 0 | 0 | 1 |
| A: known atoms and local interfaces, new global shape | 12 | 0 | 0 | 0 | 6 |
| B: known atoms, new local interface | 1 | 0 | 0 | 0 | 0 |

These external AST-like labels arise only from exact restricted arithmetic parse in evaluator, not model. Strata overlap. Depth includes unary sign nodes; "depth 1" can include simple unary or binary. Only 12 novel whole type shapes with all local witnessed, 1 new interface; no unseen atom stratum, do not infer unsupported-interface generalization. Strict raw RHS absence is literal substring, stronger lexical novelty but alone not a proof against every memorization mechanism; compiled native actions and actual independent output behavior support the restricted arithmetic mechanism. New-value stratum 120 excludes arithmetic values in verified train annotations/prior numeric lexeme, not proof absent in all conceptual forms. The former 86 strict raw criterion covers all raw training bytes.

## Method and physical boundary
Model probabilities from frozen root stable log-domain causal decoder; no evaluator operation/AST/trigger details passed to it. Full teacher-forced raw log score includes every byte and reset per original problem. Each greedy call starts only from its actual raw prefix; same per-arm model reset reused pure exact base argmax cache keyed by observed suffix, no test-dependent model parameter. Sparse base-mode + deterministic atom candidate gives actual full-law argmax. No target list or output length. Fixed external stop at first generated '>>' for conditional arithmetic, first generated complete final numeric marker line for Q-only, otherwise TRAIN-derived cap. All raw data and predictions remain local; note stores aggregate counts only. Measured complete sequential independent evaluation wall 115.9506 s, prep 0.5026 s, peak RSS 105,648 KiB, per-arm including external index build and both generation tasks approximately 28–30 s. Not a GPU or production throughput benchmark; no claim full cost superior to mature LLMs.

Source SHA256 frozen before TEST parse:
gsm_raw_arithmetic.py 7f59a363b7e1f0dbece0645ac4017f9fbbb23e399035b0a635eec9a42c7c334d
gsm_arithmetic_deploy.py d7662435bc63cf54bfe594a1ff41dc8c7effe8af8da61480e79c53a2f6c1661d
gsm_compose.py f7bbbe5230599cf2f7f29bbf7a73ac1d551d2c4cb2a5f4f09a178ff2ddbf030c
gsm_compose_deploy.py b2af28fb82765e7d44067d73c580b86d86b7155573736674e1efa538711fc7e7
External helper pretrain_critic_gsm8k_eval_20261231.py f42e4a69389a428acb87139d87d499ef519a1d6c3e4d16184a069115d43cc39f
External runner pretrain_critic_gsm8k_runner_20261231.py f5017ef0b581113f7bbef7ea0d56e18efb94566ee15eb5af62d0ca41f8d20d84
External adapter pretrain_critic_gsm8k_deploy_eval_20261231.py 2bf4cea3adb9c426e5a42affbebe12843a7d8ccbc02578303776c0acfdedb8c3
Complete aggregate JSON: pretrain_critic_gsm8k_result_20261231.json. No TEST data passed to the four fit agents. Parent separately authorized pre-frozen VX1 lexical/producer comparison (raw NLL only) after this main run; report independently, not jointly fit composed model.

## Verdict
PASS for the actual low-bit **arithmetic execution module learned from annotated raw text**: native arithmetic associations and precedence transfer to unseen operands/values and deeper compositions, real 1,347-byte module atop 870,927-byte base; strongest offered noncomputing control is larger and predicts computed values far worse. It provides a substantive intermediate step, not autonomous reasoner. FAIL for solved full GSM8K Q-only, general language superiority or end-to-end 70B/10k token/s claim. No refit using TEST; any further autonomous routing/word-problem research needs new prospective independent data/benchmark. 
