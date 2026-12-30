# First learned dependent variable-depth operation from raw likelihood

This package contains an actual trained portable raw predictor, its conditional mathematical transfer proof, and independent tests. The generic program grammar is a structural prior; the learner selects its fields, roles, write/read rules, direction, trimming, rate and whether to use it using raw causal likelihood. This is not general natural-language grammar induction, not an unrestricted neural architecture discovery, and not a 70B-class result.

## Main result

[Record fold](record_fold.md) discovers a two-argument map over raw records and a variable-length dependent fold, among 3,012 schemas. No named question marker, relation annotation, answer label or forced output. Portable model 3,310 gzip bytes (background alone 3,291); initial finite train fit 22.03s CPU, +6,500.798 nats on 65,400 raw bytes. The global ≤1-read control learns a different unary program and improves only 2,534.279 nats. The proof establishes arbitrary depth ≥2 with the declared raw grammar and defined lookups. A proper learned mixture emits the entire correct name and line delimiter with probability ≥3/4, so unconstrained greedy decoding succeeds. One-read query shape collides with a writer, and is explicitly outside the guarantee.

[Independent transfer](fold_transfer.md): 1,308/1,308 and 760/760 full terminated correct outputs on previously seen dev strata with four/eight facts, and separately preregistered NEW diagnostics 960/960 at six facts and two steps, 668/668 at nine facts and **three steps**. All complete counterfactual groups solved there. Depth one fails 0/1,724, as predicted by the proof. Whole-text bpb on four-fact dev 8.285 is worse than the small ordinary Transformer 3.885. This is successful learned compositional operation and exact raw generation, not general language quality or GPU superiority. Original final/test unopened.

## Other verified results

- [Adaptive source policy](adaptive_probe.md): exact finite-horizon orbit decision trees with budget-aware fallback. Two probes improve raw fit, but not the counterfactual answer and do not actually use the first result to address the second. [Closure proof](closure.md) establishes why the fixed earlier writer cannot convey the independent varying relation even with arbitrarily many reads. The new record-fold changes the writer, rather than adding futile depth.
- [Normalized nominal pointer](raw_orbit_pointer.md) and [learned boundary identity](raw_marked_orbit.md): repaired alias comparator and proper word/marker product. The latter changes greedy full-string success from 0 to 1,246/1,308 on fixed-shape dev, but number-of-facts transfer still fails. Separately measure content and formatting.
- [CLUTRR overlap audit](clutrr_alpha.md): 223/356 validation prompts alpha-equivalent to full public training under the narrow bracketed-name canonicalization, rather than 162 literal duplicates; 133 remain under this criterion, not the prior 194. Actual fitted subset overlaps 30/356. No assertion of complete graph-isomorphism filtering. [Frozen rescore](clutrr_alpha_rescore.md) on 133 unmatched yields joint/lexical/supervised NB 9/9/30 correct and a worse answer likelihood despite +60.15 nats overall raw gain.
- [Exact latent segment fitting](segment_joint_certified.md): sum-over-boundaries before maximization, mandatory cuts and certified fallback; correct on actual fixed hypotheses but slower than compact direct scoring at small workload. No universal speed.
- [Causal graph path edit](causal_path_edit.md): finite compositional actions over uncertain graph walks, exact proper path marginal law and block elimination for coupled shared edits. Standard weighted automata/Schur tools specialized to this planned architecture; 2,520 exact candidate controls. Requires common-space transience and an actual learned causal graph; not yet a natural-text result.

## Reproduce

Python stdlib for the record model, NumPy for some previous training helpers; earlier packages supply public generators and baseline modules.

```sh
export PYTHONPATH=../phase4:../phase3:../phase2:../next/raw_lm:../next/clutrr:${PYTHONPATH}
python -c 'import factorfit as z,json,base64; print(json.dumps({"docs_base64":[base64.b64encode(e.raw).decode() for q in z.groups("train",2,65536) for e in q]}))' > train_docs.json
python record_fold.py train_docs.json 10 32
python record_fold_deploy.py train_docs.json record_fold_result.json model.gz
python fold_transfer.py record_fold_deploy_result.json
python fold_transfer.py record_fold_deploy_result.json record_fold_one_read_result.json
python causal_path_edit.py
python test_adaptive_probe.py
python train_orbit_protocol.py --docs-json train_docs.json --output models.json
```

The explicit separator library was itself selected by the preceding raw two-part dictionary model; input generation and frozen primitive grammar are documented. Checkpoint JSONs include full packed background/model parameters, not raw training data. All raw dev and newly preregistered diagnostics are separate from original final. Do not use them for tuning. The stable log posterior and absent fallback were added after independent implementation review without changing fitted checkpoint bytes or results; depth-cap diagnostic count may change as the new executor rejects before performing an excessive read.

Next: broaden the data-derived parser, portability across genuinely different raw grammars and natural text, and jointly learn semantics of graph paths; then test cost of correct generation against strong comparable systems. No claim of arbitrary-model speed or a reason to rent GPU on this small structured task.
