# Exact numerical recurrent edits and stronger falsification on text

The project now has two working learned raw structured-language mechanisms (dependent fold and evidence-driven latent convention), and a genuine small attention hybrid. This package advances the mathematics of the numerical backbone and tests where the present natural-text mechanism still fails. No 70B-class quality or GPU speed is established.

## General mathematical and training results

- [Exact recurrent edit](recurrent_edit.md): for an arbitrary shared low-rank transition edit of a fixed causal LTI state-space layer, a formal Volterra resolvent computes the **entire modified trajectory**, including changes to its own future inputs. Finite block-Hankel rank characterizes minimal exact linear positional memory; not a nonlinear universal representation. 6,426 exact finite-field state/time checks. Full preparation/precision/downstream loss costs matter.
- [Positional harmonic criterion](positional_harmonic.md): relative weights on a compact cyclic orbit have finite linear Hankel memory iff their continuous kernel has finite Fourier support. A one-plane nonconstant rotary softmax requires infinite exact linear rank for irrational phase and exact period rank for rational phase. A derived Fourier error tail gives positive approximate kernels and bounds normalized value error; not final network accuracy. Preserves the mathematical symmetry rather than asserting all recurrence equals softmax.
- [Actual joint neural/native objective](joint_objective.md): equal additional 1,308 Adam updates, with a reevaluated finite discrete operation library, improve joint TRAIN likelihood 1,563.08 nats vs separate learning. Both extra epochs nevertheless worsen longer structured inputs relative to doing nothing; same 14-byte operation selected. We stop further toy epochs. This is real joint continuous/discrete objective, not fully low-bit learning.
- [Latent parser](latent_record_liveness.md): exact common-background hubs factor redundant arcs (20,875→2,504 on a 50-byte all-cut diagnostic); relative likelihood cancels raw background products and reduces exact integer bit width; proper hazard and αβ sufficient statistics without forced boundaries. Conditional/sparse exactness, not natural quality or general throughput.

## Real text: strong controls and limits

- [Typed graph action](typed_categorical_path.md): exact 149 active raw rows shared by all models, learned eligibility happens to select answer boundaries in this marked synthetic family prose. Proper state-free D4 categorical head beats code-priced lexical presence and path parity. Even uncoded continuous full literal relaxation gives at most small additional fit; bag feasible 804.326 nats > numerical route upper803.299. No relation composition claim, no more parity or precision sweeps. [Exact categorical joint objective](joint_categorical_path.md) covers soft state probabilities and proper full segment likelihood.
- [Natural copy support](natural_copy_support.md): among the 133 alpha-unmatched previously used CLUTRR examples, only41 gold stems occur contiguously in the input even with free newline, 0 full terminated strings, and26 lack at least one byte. An oracle direct-only whole-copy mixture can remove at most 403.355 of1,604.080 lexical answer bits, not an upper on semantic emitters or ranking. Genuine learned output semantics are necessary.
- [Remove-markup falsifier](markup_ablation.md): raw CLUTRR bracket writer disappears after all bracket characters removed with same train-only training procedure. [Learned source-role](source_role.md) nevertheless finds a useful unmarked domain-specific byte type without hand-specified capitalization, but it does not transfer to different WikiText text; local refit selects role OFF. Strong literal and zero-key controls retained. The [lineage posterior](lineage.md) models uncertain spelling ancestry, not semantic equality.
- [Real CPython text retrieval](raw_parametric_retrieval.md): literal 62-byte causal cache selected by train, improves independent errors chapter WB2 2.87562→2.69658 and WB4 2.44558→2.32240 raw bpb; more elaborate parameterized retrieval is weaker. [Learned program tree](joint_raw_program_tree.md) on separate modules chapter fails against stronger WB4 and no-reference ablation; no table sweep.

## Reproduction

```sh
export PYTHONPATH=../phase6:../phase5:../phase4:../phase3:../phase2:../next/raw_lm:../next/clutrr:${PYTHONPATH}
python recurrent_edit.py
python typed_categorical_path.py CLUTRR_TRAIN.json ../phase6/affix_edges_clutrr.json ../phase6/typed_writer_clutrr.json
python typed_path_relaxed.py CLUTRR_TRAIN.json ../phase6/affix_edges_clutrr.json ../phase6/typed_writer_clutrr.json
python natural_copy_support.py ../phase3/categorical_checkpoint.json
python -c 'import base64,json;open("nnref.bin","wb").write(base64.b64decode(json.load(open("../phase4/nnref_checkpoint.json"))["blob"]))'
python joint_objective.py nnref.bin
RAW_TRAIN_JSON=CLUTRR_TRAIN.json python markup_ablation.py
RAW_TRAIN_JSON=CLUTRR_TRAIN.json python source_role_bench.py
```

CPython source versions and reproduction commands are pinned in the relevant runners/notes. WikiText internal TRAIN-only row split and source revision are documented; no official final/test. Checkpoints contain learned aggregate models (not full raw source documents). Do not reuse consumed dev as untouched evaluation. Still CPU and no paid GPU.

Next work: actual low-bit numerical sequence backbone and learned positive position/attention kernel, richer latent semantic operators, meaningful unmarked raw source and proper joint learning.
