# Shared candidate likelihood and resource-bounded acceptance

## Decision and semantics
Objective: verify all actual tied discrete gate edits or a strict checkpoint improvement in the existing normalized raw-latent-v2 parser, reducing complete work without altering the likelihood or training data. Separate per-candidate replay (with last unused transition marginalized) is the stronger fallback, not a deliberately naive path. The common signed DAG evaluator can help when sparse actual edge change support is already known; a full universal positive-weight latent graph may be exponentially larger than the relevant candidate union, so do not build it by default. The proposed shared route is admissible only for identical exact branch/state-generating kernel implementation and config, and a common fresh causal canonical arena with complete immutable state identities and pure laws. A structural gate-tree change can alter which branches have positive weight but not the underlying skeleton. Different parser/memory operations or state representations need separate proven equivalence/group, not automatic sharing.

At byte t, maintain a candidate-indexed map of nonnegative joint prefix masses α_e(s) on its own retained states. Form the union U_t of full state identities with at least one retained candidate mass. For each union state generate emissions ONCE, evaluate weights separately by each candidate's exact tied gate paths, and obtain per-candidate observed mass. Do all emissions before any transition exposes current raw symbol. Then generate transition skeleton once per union state, apply its candidate-specific normalized branch weights, merge each candidate's same-state next masses separately. Induction on t gives identical full exact candidate likelihoods to independent replay; no likelihood mass crosses candidate boundaries. States absent in all current retained candidate maps need not expand; candidate-specific zero weights allowed, no hidden universal DAG. Final transition marginalize if score-only. When bounded, each candidate separately omits first discarded prefix mass against admissible suffix lower/upper, same theorem from independent verifier. Common union traversal can change order of per-candidate bounded retention (not semantics); exact enclosures are the requirement, not identical approximate beams.

Optional shared gate cache: canonical full JSON strings of gate trees interned into unique IDs (equality, not probabilistic fingerprints). Each gate probability depends only on denominator, exact tree, features, action; missing gate uses distinguished ID0 and denominator default. Per-cut exact cache keyed by (denominator, tree ID, immutable features, action), deduplicating equal gate evaluations across roles/candidates when exact tree same; unhashable features bypass. No cross-cut hidden state or stale candidate weights. Branch weight products and all candidate mass multiplications remain charged, so fewer tree walks alone do not establish speed. Exact background config equality can share the b_t tape and reserve-only suffix arrays; arbitrary custom suffix provider not reused across candidates. Construction/checkpoint serialization, union maps and candidate-index lists, old/emission/new state maps, branch skeleton lists, exact rational local weights, cache and intern objects included in resource scope. Current Python ledger frontier_pair_records_peak counts simultaneous mass-map entries only, not total memory bytes.

The user gives resource/quality contract. For an exact best candidate ID with fixed tie order (first index wins equality), select highest lower (score,−index); certify iff its lower rank dominates every competing upper rank. For strict checkpoint improvement compare new lower>old upper; reject strict gain if new upper≤old lower; any overlap remains unresolved. A cached incumbent interval is valid only for identical immutable checkpoint, raw corpus/reset structure, exact kernel implementation and score contract, with version/preparation/verification accounted. Do not compare a broad candidate bound to binary64 incumbent as if exact. This isolated acceptance helper does not secretly spend for higher precision or a larger cap; call the resource selector / exact fallback if unresolved. Full exact scores, exact winner identity, strict-improving step and posterior statistics are different requested outputs.

Automatic resource grouping within shared route: given state record cap per candidate plus declared joint candidate-frontier record capacity C, form groups in input order so sum of declared caps of enabled candidates≤C (disabled independent BG needs no latent state map). This is sufficient capacity in that record model, not a full memory-byte guarantee. A singleton group uses direct independent evaluator; state cap is never silently lowered; if one declared frontier does not fit, report route inadmissible. All groups return same certified intervals; exact no-omission vector independent of grouping. The common selector may choose separate replay even if joint group fits; no presumed performance. If actual cost/uncertainty changes use prior work's full ledger, exact interval certificates and resumable portfolio where preconditions hold, not a tuned batch constant.

## Actual raw span-bank checkpoint control

Training's existing diagnostic checkpoint and fit/unseen 3 separate 7-byte docs. Enumerate every admissible adjacent integer change at each learned gate leaf (global tied occurrence replacement), including original incumbent: 18 candidates, 17 nontrivial neighbors. Exact separate rational and shared rational complete vectors identically equal with/without gate caching; 5 neighbors strictly improve TRAIN likelihood. Among this fixed candidate set exact best is boundary leaf 1, count 1→0, +1.2163133652662315 train nats. This is a real accepted discrete move, not a proof of global parameter/architecture optimality. The selected winner evaluated once on predeclared unseen-name diagnostic after choice: exact score EQUAL to incumbent, no unseen gain (independent Fraction equality verified); no fitting to holdout. Does not imply broad reasoning/language quality.

Full three-doc ledger (all candidates):
- independent separate: 6,210 state skeleton evaluations, 19,200 generated options (including zero-weight), 22,332 gate path uses. Peak simultaneous frontier mass entries126, bank node end max3.
- shared exact: 375 union state skeleton evaluations, 1,158 generated skeleton options, still 6,210 active candidate-state pairs, 19,200 weighted option pairs, 22,332 gate uses. Peak union width63, peak retained candidate pairs1031, simultaneous frontier mass entries2062, bank node end3. Thus 16.56× fewer actual branch/state skeleton calls, not 16× wall-time or FLOPs.
- exact gate cache: 462 actual tree walks, 21,870 cache hits, max36 cache entries at one cut, product/weighted option work unchanged.
- timings paired after warmup, tiny cloud CPU diagnostics with variability. First run median separate .2769s, shared no-cache .2142s, shared exact-cache .1968s. Second run median separate .2119s, no-cache .1656s, cache .1813s (one cache run .2867s). Sharing skeleton reduced median on both, cache's incremental elapsed advantage not robust despite fewer walks. Do not force cache or extrapolate to GPU.
- grouping under declared joint one-frontier record cap256, state cap64: all 18 candidates grouped [4,4,4,4,2], exact vector unchanged, peak simultaneous frontier records504 vs2062 full joint. One .307s control (slower than separate/large group); resource alternative, not proof batching faster.

Bounded score/rank with directed Decimal digits32:
- caps1/4/16 unresolved exact best (all independent rational scores enclosed; positive vs cached exact incumbent can be certified for subsets, not full winner).
- cap32 proves exact total-order best identity 1 among all18 despite omissions. 318 union skeletons, 4,722 active candidate-state pairs, 993 generated skeleton options, 15,318 weighted options, 15,945 gate uses, 1,536 omitted prefix terms; 49,152 deterministic priority comparisons. Simultaneous frontier mass records1557. Only rank is exact; individual score intervals nontrivial. Cap64 no omissions, 2062 mass records. In a same-digits paired tiny test, median cap32 rank completion .1563s vs cap64 .1886s; no scale claim, min-scan priority overhead could dominate dense real jobs.
- All 5 bounded group levels enclose independent exact vector; no rejection/accept based on guessed tail mass. No paid GPU or user-PC compute.

Implementation: `raw_latent_shared_candidates.py` exports score_many_document, score_many, score_batched, relation, best_identity, acceptance_bounds, regression; dependency independent raw_latent_certified.py. Fixture uses training's raw_latent_v2, raw_span_bank_v2 and corrected raw_relations. Exact semantic preconditions of reconstruction (same kernel/program) and certified acceptance separately documented. Only valid group of known same-model branches; further general architecture transitions not assumed cheap.

Raw second run results:

{
  "selected_unseen_log_gain": 0,
  "bounded_rank_seconds": {
    "bounded32": [
      0.1655888050008798,
      0.1562943989993073,
      0.15393074999155942
    ],
    "full64": [
      0.18863689100544434,
      0.17478499599383213,
      0.2347150189889362
    ]
  },
  "batch_plan": {
    "groups": [
      4,
      4,
      4,
      4,
      2
    ],
    "pair_cap": 256,
    "peak_frontier_records": 504,
    "seconds": 0.3070652309979778
  },
  "candidates": 18,
  "labels": [
    "incumbent",
    [
      "boundary",
      1,
      0
    ],
    [
      "boundary",
      1,
      2
    ],
    [
      "boundary",
      3,
      1
    ],
    [
      "boundary",
      3,
      3
    ],
    [
      "boundary",
      4,
      2
    ],
    [
      "boundary",
      4,
      4
    ],
    [
      "follow0",
      0,
      3
    ],
    [
      "read",
      0,
      2
    ],
    [
      "read",
      0,
      4
    ],
    [
      "read-rel0.0",
      0,
      1
    ],
    [
      "read-rel0.0",
      0,
      3
    ],
    [
      "read-source0",
      0,
      1
    ],
    [
      "read-source0",
      0,
      3
    ],
    [
      "write",
      0,
      1
    ],
    [
      "write",
      0,
      3
    ],
    [
      "write-source0",
      0,
      1
    ],
    [
      "write-source0",
      0,
      3
    ]
  ],
  "exact_best": 1,
  "best_label": [
    "boundary",
    1,
    0
  ],
  "true_log_gain_over_old": 1.2163133652662315,
  "exact_improving": 5,
  "separate": {
    "expanded": 6210,
    "emission_options": 12870,
    "transition_options": 6330,
    "gate_uses": 22332,
    "retained_peak": 63,
    "frontier_mass_records_peak": 126,
    "bank_nodes_final": 3,
    "max_options": 7
  },
  "shared_no_cache": {
    "union_states": 375,
    "active_pairs": 6210,
    "emission_options": 780,
    "transition_options": 378,
    "weighted_option_pairs": 19200,
    "gate_uses": 22332,
    "gate_walks": 22332,
    "gate_cache_hits": 0,
    "omitted_events": 0,
    "priority_comparisons": 0,
    "union_width_peak": 63,
    "retained_pairs_peak": 1031,
    "frontier_pair_records_peak": 2062,
    "gate_cache_peak": 0,
    "bank_nodes_final": 3,
    "max_skeleton_list": 7,
    "max_candidate_width": 63
  },
  "shared_cache": {
    "union_states": 375,
    "active_pairs": 6210,
    "emission_options": 780,
    "transition_options": 378,
    "weighted_option_pairs": 19200,
    "gate_uses": 22332,
    "gate_walks": 462,
    "gate_cache_hits": 21870,
    "omitted_events": 0,
    "priority_comparisons": 0,
    "union_width_peak": 63,
    "retained_pairs_peak": 1031,
    "frontier_pair_records_peak": 2062,
    "gate_cache_peak": 36,
    "bank_nodes_final": 3,
    "max_skeleton_list": 7,
    "max_candidate_width": 63
  },
  "times_seconds": {
    "separate": [
      0.2118560380040435,
      0.21787026700621936,
      0.19440962999942712
    ],
    "shared_no_cache": [
      0.16559991700341925,
      0.19433543599734548,
      0.15085766700212844
    ],
    "shared_cache": [
      0.18131881099543534,
      0.2867121379968012,
      0.14128080899536144
    ]
  },
  "bounded": [
    {
      "cap": 1,
      "certified_best": null,
      "positive_vs_exact_old": 0,
      "possible_vs_exact_old": 18,
      "positive_vs_bounded_old": 0,
      "unresolved_vs_bounded_old": 17,
      "ledger": {
        "union_states": 51,
        "active_pairs": 378,
        "emission_options": 87,
        "transition_options": 84,
        "weighted_option_pairs": 1332,
        "gate_uses": 1362,
        "gate_walks": 336,
        "gate_cache_hits": 1026,
        "omitted_events": 309,
        "priority_comparisons": 309,
        "union_width_peak": 3,
        "retained_pairs_peak": 18,
        "frontier_pair_records_peak": 54,
        "gate_cache_peak": 22,
        "bank_nodes_final": 1,
        "max_skeleton_list": 3,
        "max_candidate_width": 1
      }
    },
    {
      "cap": 4,
      "certified_best": null,
      "positive_vs_exact_old": 1,
      "possible_vs_exact_old": 18,
      "positive_vs_bounded_old": 0,
      "unresolved_vs_bounded_old": 17,
      "ledger": {
        "union_states": 99,
        "active_pairs": 1230,
        "emission_options": 177,
        "transition_options": 156,
        "weighted_option_pairs": 4185,
        "gate_uses": 4056,
        "gate_walks": 414,
        "gate_cache_hits": 3642,
        "omitted_events": 798,
        "priority_comparisons": 3192,
        "union_width_peak": 7,
        "retained_pairs_peak": 72,
        "frontier_pair_records_peak": 216,
        "gate_cache_peak": 28,
        "bank_nodes_final": 1,
        "max_skeleton_list": 3,
        "max_candidate_width": 4
      }
    },
    {
      "cap": 16,
      "certified_best": null,
      "positive_vs_exact_old": 3,
      "possible_vs_exact_old": 18,
      "positive_vs_bounded_old": 0,
      "unresolved_vs_bounded_old": 17,
      "ledger": {
        "union_states": 249,
        "active_pairs": 3234,
        "emission_options": 468,
        "transition_options": 324,
        "weighted_option_pairs": 10866,
        "gate_uses": 11073,
        "gate_walks": 438,
        "gate_cache_hits": 10635,
        "omitted_events": 1488,
        "priority_comparisons": 23808,
        "union_width_peak": 29,
        "retained_pairs_peak": 279,
        "frontier_pair_records_peak": 821,
        "gate_cache_peak": 28,
        "bank_nodes_final": 1,
        "max_skeleton_list": 3,
        "max_candidate_width": 16
      }
    },
    {
      "cap": 32,
      "certified_best": 1,
      "positive_vs_exact_old": 4,
      "possible_vs_exact_old": 13,
      "positive_vs_bounded_old": 3,
      "unresolved_vs_bounded_old": 11,
      "ledger": {
        "union_states": 318,
        "active_pairs": 4722,
        "emission_options": 615,
        "transition_options": 378,
        "weighted_option_pairs": 15318,
        "gate_uses": 15945,
        "gate_walks": 462,
        "gate_cache_hits": 15483,
        "omitted_events": 1536,
        "priority_comparisons": 49152,
        "union_width_peak": 44,
        "retained_pairs_peak": 535,
        "frontier_pair_records_peak": 1557,
        "gate_cache_peak": 36,
        "bank_nodes_final": 3,
        "max_skeleton_list": 4,
        "max_candidate_width": 32
      }
    },
    {
      "cap": 64,
      "certified_best": 1,
      "positive_vs_exact_old": 5,
      "possible_vs_exact_old": 10,
      "positive_vs_bounded_old": 5,
      "unresolved_vs_bounded_old": 4,
      "ledger": {
        "union_states": 375,
        "active_pairs": 6210,
        "emission_options": 780,
        "transition_options": 378,
        "weighted_option_pairs": 19200,
        "gate_uses": 22332,
        "gate_walks": 462,
        "gate_cache_hits": 21870,
        "omitted_events": 0,
        "priority_comparisons": 0,
        "union_width_peak": 63,
        "retained_pairs_peak": 1031,
        "frontier_pair_records_peak": 2062,
        "gate_cache_peak": 36,
        "bank_nodes_final": 3,
        "max_skeleton_list": 7,
        "max_candidate_width": 63
      }
    }
  ],
  "selected_unseen_exact_equal": true
}

First run paired timings (same exact vector):
{
  "separate": [
    0.27692389700678177,
    0.2762131649942603,
    0.28187645999423694
  ],
  "shared_no_cache": [
    0.21415560301102232,
    0.2105716799997026,
    0.2547070439904928
  ],
  "shared_cache": [
    0.1915477740112692,
    0.19680609300849028,
    0.2113931529893307
  ]
}

**Independent critic PASS.** Correct interpretation of resource grouping: every group returns sound intervals for the same exact scores, not necessarily identical intervals under omissions (traversal order can change retained prefixes); only no-omission exact vector is invariant. Same pure fixed kernel, canonical state identities, independent candidate masses, per-cut all emissions before transitions, cache tree IDs/denominator/features/action and default role semantics, exact background grouping and fixed tie comparison checked. Pair cap remains state-record accounting only, not physical memory. No duplicate rerun required.
