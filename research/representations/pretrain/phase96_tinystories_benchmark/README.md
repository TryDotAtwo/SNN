# Controlled TinyStories same-data, near-same-storage comparison
Official original TinyStories dataset (Eldan & Li, arXiv:2305.07759), revision f54c09fd23315a6f9c86f9dc80f725de7d8f9c64. Deterministic first complete train stories within prior corpus-size cap: exactly **5,464,305 raw bytes / 6,533 stories**. Both models receive the same bytes and per-story resets. Official validation first complete stories within fixed prior evaluation workload (248,652 bytes/287 stories) was retrieved only AFTER both trained physical checkpoints and evaluator freeze. No validation fitting or passage selection.

## Actual models and source cost
* Persistent discrete FNG2: learned11,295 positive integer context rows, max selected context15, physical **108,344 bytes**. Actual source training34.734s and source leave-one-story count-out smoothing27.786s (fixed full-FIT dictionary/quantization, not independent source validation), selected eta1. Direct source FNG1 bpb1.49757; source calibrated count-out bpb1.51564, not a test. No backprop or target count updates. Source proposal/pruning numerical (not global directed certificate).
* Conventional reference byte Transformer: two decoder layers, width40,5 heads,49,800 parameters, tied embeddings, RoPE, context512 derived from source median, actual serialized fp16 deployed **99,724 bytes** within same physical budget. One complete SGD pass over all5,464,305 targets,221 AdamW steps (fixed per-story/chunk causal resets). Variance-controlled initialization and source-only measured thread/batch pilot,2 threads/B64. Actual235.863s train +49.871s pilot +other =289.045s successful all-in; earlier stopped slow/poor-init attempt ≥66.878s/45,347 learned targets extra. Online train loss3.99884bpb includes early training, not final source score. One conventional width-max configuration and one pass, **not an optimized transformer frontier**; different passes/compute, no claim matched training speed or optimal hyperparameters.

## Prospective actual raw validation
| | FNG2 discrete | One-pass Transformer |
|---|---:|---:|
| Model bytes | 108,344 | 99,724 |
| Raw bits/byte | **1.465929–1.465933** | 3.041016 |
| Full checkpoint fee once over this validation workload | 4.951733–4.951737 | 6.249485 |
| Measured score time | 1.0095s | 7.3897s (+.0107s decode) |

FNG2 actual directed native raw NLL364,506.287–364,507.236 bits; Transformer actual decoded fp16 numerical log likelihood756,154.834 bits under declared causal chunk contract. FNG2 reduces raw log loss by51.79% relative to this concrete small one-pass reference. This is the same data and comparable storage, not equivalent optimizer updates or training compute. A better trained/deeper/longer-context transformer may differ; no claim superiority to optimized neural models, general language reasoning, 0.5B pretrained Qwen or 70B. The prior Qwen practical gap remains distinct. 
Actual public dataset body bytes and model checkpoints are NOT uploaded here; source/aggregate only, dataset license/redistribution constraints respected. Reproduce using fixed official revision and exact complete-story parser.
