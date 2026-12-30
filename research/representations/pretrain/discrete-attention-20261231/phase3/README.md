# Towards causal segment induction and genuine compositional transfer

This package continues the independently audited raw discrete learner. It contains exact mathematics, working mechanisms and negative results; not a trained competitive 70B-class model or accelerator benchmark.

1. [Open-name segment law](open_name_segments.md): proper repeated-handle/fresh-spelling mixture, latent boundary dynamic programming when the raw prefix determines future state, correct raw-prefix marginal rather than forcing an unobserved terminal boundary. Exact rational controls. [Executable integration](segment_adapter.md) uses the same raw relational bank; unconditional whole-segment or KMP restart gates select OFF at the tested fixed heads. Useful retrieval requires learned causal activation.
2. [Symbolic support masks](symbolic_masks.md): input-derived constraints characterize literal-copy support for *any* delimiter mask, instead of testing identities one at a time. New compound fronts open support but do not produce learned two-hop reasoning. [Factor front diagnostic](factor_front.md) finds correct bytes physically available yet the trained router never selects them.
3. [Marginal categorical optimizer](categorical.md) allocates discrete probabilities for background, lexical residual and a native specialist. Exact real objective at the declared finite grid; floating implementation and model-price limits explicit. [External CLUTRR](clutrr_residual.md) and [stronger readout comparison](clutrr_marginal.md) improve overall text prediction but not correct answer likelihood or accuracy on the previously inspected dev. Full official test remains unopened.
4. [Equality-pattern comparator](pstring.md) transfers new names at fixed four facts but fails at eight facts; matched smaller checkpoint cap fails even train. Greedy raw continuation produced correct initial two bytes at fixed size but no properly LF-terminated answer. Conditional closed-set accuracy is not actual successful generation; see the recorded deployment result.
5. [Typed gate quotient](raw_latent_gate_quotient.md) safely excludes equal tied candidates before latent expansion using a proved abstract feature domain; no hidden baseline-only assumptions, exact score equivalence. [Paired suffix](latent_paired_suffix.md) has a correct signed certificate but loses elapsed time on the small actual checkpoint, so it is parked for speed.

## Reproduction

From this directory with Python 3/NumPy, reference the earlier verified packages without copying source documents:

```sh
export PYTHONPATH=../phase2:../next/raw_lm:../next/clutrr:${PYTHONPATH}
node check_open_name_segments.mjs
python test_symbolic_masks.py
python test_byte_classes.py
python test_segment_adapter.py
python run_segment_control.py
python test_categorical.py
python train_categorical.py
python clutrr_residual.py residual_checkpoint.json
python clutrr_marginal.py categorical_checkpoint.json
python pstring_deploy.py pstring_checkpoint.json
python factor_front.py ../phase2/factorfit_checkpoint.json supplementary_heads.json
```

The CLUTRR drivers read only pinned public train and previously inspected development. The pstring program uses train plus previously spent synthetic development if its explicit gate permits; do not use a sealed final as a repeated development set. The typed quotient and signed suffix verifiers use the earlier raw latent fixture and shared-candidate evaluator from `../phase2`; their APIs and test contracts are in the corresponding notes. The checkpoint JSONs store fitted aggregate code/weights and public diagnostics, not source data.

Proceed by learning a portable operation (not merely an answer template), with a strong matched baseline, raw termination/success probability, and cost through the correct result. No new GPU measurement without a decision-changing target and a real useful model.