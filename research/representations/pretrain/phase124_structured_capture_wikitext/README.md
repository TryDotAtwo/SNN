# Phase 124 — structured capture from raw WikiText: a weak source result and resource limit

This is a bounded, source-only experiment on exactly the same WikiText-2 raw-v1 training bytes as [Phase 123](https://github.com/TryDotAtwo/SNN/tree/8398927c18fdf4446a323b3f9b5ebfafedfbf4fb/research/representations/pretrain/phase123_predictive_state_wikitext). No validation or test bytes were acquired. The trained old predictive-state checkpoint (231,013 bytes) is frozen. The new source model jointly offers boundary capture, typed key/write relation, variable-length expression and exact positive cursor weight; it is not a Transformer-quality benchmark. The finite offer is at most one guard field, at most three expression nodes. Other operations, guards and joint births are unresolved, not excluded.

## Actual measured outcome

- 10,914,845 training bytes, 629 heading-delimited documents, identical source SHA-256 in `actual_source_aggregate.json`.
- One independently decoded and replay-verified incumbent at 728.445 s, checkpoint 231,032 bytes, +19 bytes. Pure composed capture (concatenating current/previous observed spans), **not keyed memory**. Gate positive tickets 47 and 68.
- Exact directed source likelihood gain: [167.4297498847, 167.4297502057] bits. Subtracting physical code fee of 152 bits gives **[15.4297498847,15.4297502057] paid bits** over the frozen old model, about 1.414e-6 bits per source byte.
- Actual total 1,200.360 s under the 1,200 s wall contract, peak RSS 577,028 KiB (hard address-space limit 4,175,609,856 bytes). Outcome **resource partial**. Seven guard groups admitted, one strict incumbent. No separately verified better identity/same-state copy control; zero lower bounds are incumbent old-model fallback, not a completed optimization. The previous Phase 123 identity-copy comparator earned about 958 paid bits against an earlier frozen FNG; its different base means this is not an equal-baseline or matched-time comparison. Telescoping both verified paid gains from the common FNG base gives 170.02684–170.03042 bits for the PST→MOP path versus 957.83167 bits for independent DGR, a source disadvantage of at least 787.8012 bits. Cumulative path time is at least 3,918.85 s (including actual failed PST attempt, excluding shared base) versus DGR 213.036 s; this is observed full cost, not a matched-time global optimization. Neither the weak added gain nor the limited explored menu establishes generalization, superiority, or failure of arbitrary structured operations.
- Named work is 1,228,342,132, of which 1,141,298,113 is `structured_word_vectors` and 20,269,428 `structured_decoded_full_replay`. These accounting units are not measured CPU cycles; one accepting route took 605.54 s. Retain exact decoded verification but eliminate avoidable repeated structural materialization and replay where a certified shared execution suffices.
- Upper bound for visited rate candidates: 16.583212 paid bits; global finite-menu bound remains approximately 21.7 million bits and is loose. There is no completed global search or independent quality claim.

## Reproducibility and decision

`phase124_mop_fit.py` is the actual runner, `phase124_mop_protocol.md` the original operation/learning contract, and the remaining Python files are actual changed modules. Use unchanged dependencies, data serializer and native support from the pinned Phase 123 folder. The aggregate is whitelisted; no raw text, guard values, learned lexical checkpoint, support packets, or prediction files are published. The actual command (environment with the same corpus serializer and old checkpoint):

```sh
env PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python phase124_mop_fit.py --raw phase123_wikitext_train.raw --metadata phase123_wikitext_train_meta.json --old phase123_wikitext_row_route_control.fixed_route.bin --out phase124_wikitext_mop --seconds 1200 --as-limit 4175609856
```

Continue with general residual program invention and variable-argument semantic factorization, not a larger enumeration of the same grammar. Exact finite source gains must justify the resource cost and be compared to independently trained strong conventional controls before a new held-out assessment. No GPU/Vast rental was used. No performance claim against a 70B Transformer.
