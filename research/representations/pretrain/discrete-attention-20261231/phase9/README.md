# Executable-domain raw learning, exact sampler interfaces, and stronger controls

The research still does not establish a whole competitive low-bit LLM or GPU speed. These are newly verified mechanisms and decisive controls, not replacements for the original quality goal.

## Real raw execution-style text

[Independent SymPy source and diagnostic protocol](sympy_traces.md): pinned public SymPy1.14.0 BSD-3 release docstrings, full original raw strings only (2,022 TRAIN docs2.154MB). A file-level sealed quarter remains untouched. External AST stratification is **only evaluation**, not model input. There is limited strict noncopy nested OOD support: 46 strict single-line targets with novel source/shape/operator pair,33 also absent anywhere in raw TRAIN. Tiny prior budgets give only1–2 cases, not an adequate test.

[Raw synchronous rewrite](raw_rewrite.md): conditional explicit LF record family, learn adjacent-line literal and repeated-variable templates from all raw pairs, no provided doctest markers, AST or answer positions. Whole TRAIN actual module9,185B/123rules, +122,808nats over WB2, all-source score and normalized replay verified. Open and literal comparators separately frozen; this is training likelihood and could be formatting, not executable semantics. [Independent frozen evaluation](sympy_rt_eval.json) on 1.364MB diagnostic: full raw WB2 2.649627→2.614346 joint, WB4 2.029502→2.007978. However **no learned proposal is active at any of 4,336 strict output starts**, and all arms produce 0/46 (0/33 stricter noncopy) correct full greedy outputs. Raw compression/formatting improvement, not execution semantics; no more direct-line variant sweeps. Literal model fragments not republished; reproduce from public pinned source.

[Complete nonaligned middle-map stress](fold_middle_stress.json): frozen original structured record-fold gives 90/90 complete raw greedy answers across all middle permutations n3/n4 with fixed surrounding maps/query/order, all six complete groups. This is only a small implementation stress consistent with prior proof, does not change the earlier depth-one exclusion or prove natural reasoning.

## Exact mathematical operation interfaces

- [Piecewise recurrent edits](piecewise_recurrent_edits.md): shared scalar candidate trajectory polynomial within exact causal activation regions, split by actual sign, quotient by finite candidate vanishing polynomial (CRT coefficient/evaluation representation), direct fallback. 86,400 exact integer clamp/ReLU checks. No universal speed or arbitrary floating/rounding equivalence.
- [Factorized odds](factorized_odds_general.md): proper discrete state-conditioned log-odds residual, exact per-tied-row objective and safe gain pruning; finite code and actual source/state effects still charged.
- [Sample transport](sample_transport.md) and [native source compiler](source_compiler.md): sharp finite expected sample support/covering LP, exact heterogeneous-native probability law. Call counts alone do NOT mean saved full model transitions or GPU time; stateful base must ingest actual output, along with subsequent calls/prefill. Cost/data bounds scoped.
- [Universal confidence](universal_confidence.md): causal exact mixture over constant backoff weights, regret bounds, preserve byte ranking against uniform blend. New independent CPython inputoutput chapter calibration improves frozen WB4+literal bpb2.81956→2.69420; no semantic reasoning claim, current O(T²) coefficient work.

## Actual natural-language controls and portable results

- [Native heterogeneous flow](native_flow.md): separate fresh WikiText row split, frozen portable full byte model10,487B vs10,464B baseline. 23B learned cache-confidence gate, +376.999 nats over a strong mixture on disjoint raw eval, .01861 bpb. Strong same23B source-reweighted comparator +357.09; no established unique advantage of transport formula or semantic reasoning. Exact stdlib-only streaming decoder and checkpoints. Analytic sampling-call frontier does not imply wall-clock gain.
- [Latent associative parser](latent_associative.md): rebuilt full portable exact checkpoint11,478B (39B over WB) with frozen h/g, provenance and exact ratio. Disjoint next public TRAIN chunk341docs61,884 unmarked bytes: +112.567 nats vs frozen WB2, but **same39B literal longer-context control gives +988.891**, strictly better by exact ratio; latent source loses despite expensive exact training. No further retune. Retain general latent-state evaluator and native integer gauge, not a language quality claim.

## Reproduction

Use the earlier phase packages in the module path for shared models. All model packages except literal source-fragment SymPy RT1 have portable aggregate encoded checkpoints; raw real corpora not republished. Follow actual source/provenance and prior frozen split notes; never use sealed final in fitting.

```sh
export PYTHONPATH=../phase8:../phase7:../phase6:../phase5:../phase4:../phase3:../phase2:../next/raw_lm:../next/clutrr:${PYTHONPATH}
python piecewise_recurrent_edits.py
python fold_middle_stress.py ../phase5/record_fold_deploy_result.json
python raw_rewrite.py SYMPY_TRAIN_DOCSTRINGS.json
python universal_confidence_test.py
python sample_transport_test.py
python native_flow_test.py
python source_compiler_test.py
```

Next: evaluate the frozen SymPy transfer honestly, learn actual compositional operation/source grammars, and pursue the stronger nonlinear low-bit numerical model against real matched baselines. No paid GPU.
