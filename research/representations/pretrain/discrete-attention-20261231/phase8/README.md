# Actual low-bit numerical tests, exact architecture representation, and addressed latent operations

No large-model or GPU superiority is established. We now have real matched natural-language baseline experiments, several exact representation/resource transformations, and additional structured-language learning results.

## Numerical backbone and exact representation

- [Natural numerical experiment](numeric_natural.md): prospectively fixed raw TinyShakespeare 262,144-byte TRAIN and untouched 65,536-byte internal DEV. Learned 8-bit GF(2) recurrence with exact causal tied-edit replay: 3.26178 bpb / 9,374 bytes. Same-cap lag3.19872, sparse order≤5 context tree3.16438, conventional int8-checkpoint GRU3.04100 (FP32 computation), unmatched large PPMC5 2.75087. Thus this finite-state recurrence loses to the strongest matched baselines; no DEV tuning. Actual erasure evidence on this input, not a universal horizon.
- [Typed affine hull](affine_typed_hull.md): exact all-input control-conditioned state-space representation, minimal injective affine coordinates within its contract. For the actual frozen GF(2) model, all256 global bit states reachable but only9,793 typed states including BOS versus65,792 Cartesian. Structural masks have exact per-context dimensions1..7, mean4 under uniform controls. [Actual SBC1 wire](numeric_typed_codec_result.json) compresses original9,374→9,018 bytes, saving356, with every reachable sparse probability entry identical. Dense state savings not the measured wire savings. No quality/runtime improvement.
- [Positive polynomial attention](signed_polynomial_attention.md): for arbitrary low-bit q,k and exact signed-permutation positional action, a positive even Taylor kernel admits exact integer monomial state and relative-position symmetry. Degree/physical bits from actual tolerance and bounds; combinatorial feature cost. 1,259 exact full attention checks. Not exact generic RoPE/softmax.
- [Learned positive positional kernel](positive_position_kernel.md): 2,930 candidate one/two-state kernels, algebraic proportional-kernel dedup to1,026, all raw likelihood fit on already consumed internal WikiText rows. Chosen constant unweighted cache6B; extra two-state kernel does not pay4B price. Frozen WB2 and WB4 improve with that simple cache, not evidence additional recurrence helps. [Raw automaton merge](raw_state_merging.md): literal sparse state merging collapses to2 states and residual OFF even unpriced. No more local variants.
- [Compressed observer](compressed_observer.md): general shared grammar DAG and entered-state counts for exact whole-tape deterministic transition candidate replay, including actual state updates. No universal speed claim; current weak numerical model does not justify extra acceleration experiment.

## Addressed latent convention and actual coding

- [Address-conditioned scope](raw_latent_scope.md): learn latent operation convention tied to incoming operand rather than global document or independent redraw across arbitrary fold; raw full training chooses scoped mechanism. Frozen new-size diagnostic reaches empirical identical-prefix deterministic ceiling272/352 and informative cases40/40.
- [Open surface guard](raw_open_surface_guard.md): proper mixture of structural, open raw lexical and uniform laws, document regret≤ln3. Novel synthetic n7/m4, 144 worlds, preserved exact free answers88/144 at empirical ceiling; raw law better than old spelling failure.
- Actual 16-bit positive CDF range code roundtrip on independent-reset synthetic documents, full archive21,098B including model and framing, per-document raw DEFLATE23,293B. **Different quantized probability law**, not beating its own unrounded NLL. Single-stream DEFLATE across redundant matched worlds is far smaller (2,068B); no general compression win. Python codec far slower than DEFLATE. The artifact is generated synthetic, not private/raw real corpus. Actual equal-CDF ablation attributes most text gain to spelling/calibration, not semantic operation.

## Natural raw mechanisms

- [Latent associative parser](latent_associative.md): proper exact marginal over latent raw boundaries/map states, no gold cuts, full source costs; on unmarked old CLUTRR TRAIN, 9 hard-cue joint hazards/gates exact comparisons, selected h=3/4 at ordinary marker, h=1 at learned affix cue, g=1/4, +268.976 nat raw,39B module, net52.714. Upper pruning of declared finite grid; not a verified optimum across all surviving groups or unseen corpus. Full frozen background+wire checkpoint reconstruction pending after cloud reset; source, exact comparison and scoped module reported. 
- [Gap prototypes](gap_prototypes.md), [innovation](innovation.md) and [joint source/output salience](joint_salience.md): proper latent centered operators, cold-start curvature and exact two-draw sampler. Mark-free natural cue models do not pay or identify semantic relation; new WikiText row fit chooses OFF relative to strong literal cache even with valid joint objective. No natural-language relation success claim.

## Reproduction

Use Python 3, NumPy/Autograd where documented, a C++20 compiler for the actual numerical experiment, Node for the observer verification. Earlier packages supply the shared models and raw source loaders. All provenance and comparison scripts are in accompanying notes; no official final and no raw real corpus committed.

```sh
export PYTHONPATH=../phase7:../phase6:../phase5:../phase4:../phase3:../phase2:../next/raw_lm:../next/clutrr:${PYTHONPATH}
python signed_polynomial_attention.py
python affine_typed_hull.py
python numeric_reachable_audit.py
python -c 'import json,gzip,base64;d=json.load(open("numeric_natural_checkpoints_1.json"));open("frozen_recurrent.bin","wb").write(gzip.decompress(base64.b64decode(d[1]["blob"])))'
python numeric_typed_codec.py frozen_recurrent.bin
python positive_position_kernel_check.py
python wiki_rows_loader.py
python positive_position_kernel.py wiki_internal_train.json wiki_internal_used.json
python raw_state_merging.py wiki_internal_train.json wiki_internal_used.json 90
node compressed_observer.mjs
```

For the natural numerical experiment follow `numeric_natural.md` and the prospective protocol; the frozen data splits and all comparison checkpoints are recorded. Exact codec expansion restores SBN1 semantics for a valid SBC1 artifact. No claim of real hardware benefit until full runtime layout, decoding cost and model quality are measured.

Next: a more expressive fully discrete numerical operator factorization than the failed short-horizon GF2 observer, exact and resource-aware latent parser learning, and semantic/raw composition beyond the present structured grammars.
