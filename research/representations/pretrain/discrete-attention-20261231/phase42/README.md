# Phase 42 — prospective compositional transfer and exact structural state

## SCAN official LENGTH split: learned composition, partial transfer (deterministic supervised paired strings)

The prospective question was whether generic, code-paid synchronous string rules can generalize known input/output pairs to novel output lengths. This is not raw causal language pretraining, and no neural-model or GPU comparison is implied. Source: Lake & Baroni, [ICML 2018](https://proceedings.mlr.press/v80/lake18a.html), official [SCAN repository, pinned revision](https://github.com/brendenlake/SCAN/tree/c4b756cbc010d75c912f16c42c8f15dc6b7e6c8f/length_split). For context, later neural and program-synthesis methods solve other variants and some length settings; no priority or superiority claim over those methods.

Train only first. Input and output whitespace-token IDs derived from the training pairs. No hardcoded command vocabulary, semantic operators, input parse, test labels or target lengths at inference. Candidate source patterns contain literal tokens and arbitrary nonempty, strictly shorter observed-variable spans. The exact shared template solver intersects output positions across all observed decompositions, searching literal/reference templates that may repeat or rearrange child strings. Retained direct pairs take priority over rules; they are explicitly serialized and paid, and form a lookup table rather than hidden recognition. A nonliteral query produces an answer only when all successful recursive derivations agree. Every accepted rule strictly decreases the actual serialized model size and preserves all training outputs. The resource planner admits arity menus according to observed allocation/time; skipped proposals are justified only for the local removal/encoding move, not global optimality. Candidate ranking remains heuristic and global grammar optimality is not claimed.

### Results (frozen, independently audited)
| Model | Actual model bytes | Exact whole train | Exact whole held-out | Wrong | No derivation |
|---|---:|---:|---:|---:|---:|
| Literal + nearest token edit distance | 337055 | 16990/16990 | 0/3920 | 3920 | 0 |
| Full ordinary contiguous phrase concatenation | 337055 | 16990/16990 | 0/3920 | 0 | 3920 |
| Code-pruned ordinary concatenation | 337055 | 16990/16990 | 0/3920 | 0 | 3920 |
| Learned synchronous grammar | 1173 | 16990/16990 | 776/3920 (19.80%) | 0 | 3144 |

All test input strings are unique, with zero train overlap and no OOV input/output rows. The learned model contains 94 paid literals and two learned rules: a binary operator preserving order and another reversing order. Training input decomposition menus were complete (99,796 unary and 89,256 binary observed decompositions, 7,492 source groups; 20 exact output optimizations; 7,472 local paid-bound skips; 0 unresolved; 2 accepted). Compression of the paid model on this finite paired task is 287.3×. This does **not** imply matched-quality generalization: 80.2% of held-out inputs have no derivation. Repeated deterministic failures never acquire a correct answer through resetting. No wrong answer or ambiguous output is counted as a success.

Full fit time 8.167s on CPU, process peak RSS 77,192 KiB. Frozen whole-test decode: 0.05155s grammar, 12.40508s nearest, 0.02447s full concatenation, 0.03783s pruned concatenation; process-wide eval RSS 60,260 KiB. The grammar's input-only subquery cache is shared across the panel, so this is not cold per-request latency or GPU throughput. No paid GPU resources used.

Pinned blobs: train c7f4a9d5a3ab8ceb177505a906c17bdd0a81697b and test cf40333a2e7eedd12305c5dae5ff6739a6e452ee. One full test panel opened only after validation and hashing of sources and all trained checkpoints. See `scan/fit.json`, `scan/eval.json`, `scan/test_metadata.json` and `scan/FROZEN.sha256` for exact ledger. Do not retune on this test. Reproduction: obtain the two files from the pinned official revision separately; run from `scan/`:

```sh
python shared_symbol_template.py
python synchronous_macro.py
python scan_protocol.py fit PATH_TO_TRAIN scan_length_frozen --seconds 590
# Create a fresh manifest of source and regenerated model files before reading the test.
sha256sum synchronous_macro.py scan_protocol.py shared_template_adapter.py shared_symbol_template.py scan_length_frozen/*.sgm scan_length_frozen/fit.json scan_frozen_eval.py > scan_length_frozen/FROZEN.sha256
python scan_frozen_eval.py PATH_TO_TEST scan_length_frozen
```
The archival manifest describes the original exact run; runtime/RSS fields in regenerated reports may differ. The literal-bearing checkpoint and raw corpus are intentionally not redistributed. This experiment is a partial mechanism check and does not establish LLM quality.

## Independent rigor and implementation
- Guarded count architectures: unbounded zero-test guarded equivalence undecidable; for declared continuous invariant, finite guard-action congruence and exact linear register quotient with resource-checked fallback. Source controls 4→1 registers; synthetic only.
- Learnable row sharing: exact exchangeable partition integration over row types, active/closed physical state and omitted-prior bounds; counterexample to retaining only fixed-parent per-symbol aggregate when topology is unknown. Repeated-type synthetic twelve-row control; not measured natural text.
- Shared architecture mixture decoder: matched dominant shortcut; memory reduction but direct decoder still faster in Python, bounded-odds path still slower. Source-only 519 manufactured bytes; not a natural corpus score. Dependency names in the report refer to earlier phases.
- General average conditional NLL obstruction: near-zero average loss can coexist with infinite mean full cost of attaining a correct answer on rare tasks. Exact finite-panel worst bound when task weights and trial costs are given.

All statements above were independently reviewed during the run. No new corpus was used by the source-only helper controls.
