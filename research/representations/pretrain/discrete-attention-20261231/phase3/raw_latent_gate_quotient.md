# Exact pre-expansion quotient by typed abstract gate-feature support

Decision: the paired signed-bound solver is useful mathematically but expensive on actual close gate edits. The exact support-zero insight is bigger: prove some candidates have equal current objective BEFORE expanding latent states, without assuming the incumbent's reachable support. Alternative independent/shared replay remains required for non-equivalent candidates; compute the abstract signature only when its full scan/serialization/lookup price is justified by actual possibility of deduplication. No guessed probability or magic number.

## General theorem
For a fixed raw reset corpus, fixed proper pure kernel implementation/config, and candidate checkpoint families that differ in normalized gate functions (not branch-generating state semantics), let F_r be any finite typed overapproximation of all possible feature tuples at every semantically relevant call to gate role r on this corpus, over ALL latent states, including states reachable only after a candidate edit. An exact proof of domain coverage is required; sampling old posterior states is insufficient. Gate action1 probability p_r^e(f) determines action0 by normalization. If all non-gate semantics identical and for each role/call domain F_r, gate functions agree on all f∈F_r (or their full canonical gate tree is identical when no abstract proof available), the two candidate observed evidence laws have identical branch weights throughout every possible latent path. Induction from common reset yields equal exact likelihood. If consumer only asks fixed-length score, a purely post-observation transition at the final byte can be ignored by normalization; not for final state/checkpoint continuation/statistics. This establishes pointwise score equality on the declared document corpus, not general model equivalence on future inputs. Unequal signatures do NOT imply unequal likelihoods.

Compute domains from actual raw contexts plus finite abstract latent features, deduplicate exact tuples; for each differing role, evaluate each distinct (denominator, canonical gate tree) once per tuple. Identical roles need no domain scan in same batch; unknown roles preserve exact tree identity. Non-gate metadata conservatively included in canonical signature (including nonsemantic diagnostics may miss opportunities but not false equality). Group candidates by exact signature equality (hash lookup only as verified equality, no approximate fingerprint). Then score one representative per group, propagate its sound interval to every exact-equivalent candidate. Winner certification must reason across groups, not treat equal broad intervals as independent uncertain scores: within a group all scores tied by proof, choose smallest fixed priority; compare rep lower to other-group uppers. If proposed edit belongs to incumbent's proved group, NO strict gain even with unresolved broad absolute score. This is stronger than simply memoizing floating outputs. Budget grouping and direct replay fallback from shared evaluator still apply. Coverage assumptions depend on exact factory version, raw corpus/reset and consumer; not transferable silently.

## Actual external schema (RawSpanBank version1)
This is NOT the separate RawRelations architecture; audited training's RawSpanBank code. Boundary transition uses (current raw byte, previous, previous-previous) only. Write and associated source/relation choice features append int(key in old), safely overapproximate both Boolean values. Read, read-source, follow and relation-choice emission features (previous, previous-previous, int(start==t)), both Booleans. Possible role IDs generated from actual binary selection tree internal nodes for lengths up to declared history H (write-relation length up to H−1), and declared hops D. Post-observation roles exclude last byte for score-only. Unknown role not given an arbitrary schema; preserve tree. Proof tied to actual kernel grammar, not checkpoint names or empirical samples; the helper checks exact declared factory spec but caller must still bind same code. Architecture's alternative deterministic RawRelations has different typed schema (do not reuse this one). Finite type overapproximation may include unreachable states, safe but weaker.

Provider memoized observed feature domains per type within fixed raw bytes+reset+consumer key, actual memo memory/lookup/scan/serialization counted. Typed domains may be large on long corpora; no universal cheap prefilter. Candidate equality proof works even if actual latent frontier exponential. Runtime comparison on actual same-model batch below; no GPU rate.

## Actual checkpoint diagnostic
Same 18 candidate coordinate-neighbor set (every admissible adjacent grid-leaf replacement and incumbent), fixed fit/unseen reset docs. Full shared exact and quotient-shared exact score vectors match independently. On fit no candidates group: 18 groups, no eliminated active pairs, gate signature overhead not universally useful, wall measurements tiny/noisy. On predeclared unseen names there are 14 groups: incumbent and four boundary edits exactly equal current likelihood (including best-on-fit edit), certified without separate latent expansion even with cap1 broad intervals. No score-guided pruning, no tuning using unseen, no claim broad quality; test checks semantic optimization.

Both splits: 7 differing/abstract roles, 242 role-context tuples total, 24 distinct tree/denominator pairs across roles, 760 exact gate evaluations, 4,356 signature item references (all counted). Unseen active candidate-state pairs 6,396→4,896, common kernel skeleton options unchanged 1,158 (same union). Three tiny paired CPU repetitions after warmup: unseen median full .15470s, quotient .12477s; fit no robust benefit (noise). Choose on real resource/cost; cannot promise prefilter speeds a different corpus. Exact group tie permits rejecting no-gain proposal without expensive score precision. If no groups, retain verified direct/shared fallback, no forced extra scan.

Sources: prior typed abstract-interpretation idea broadly established (a sound overapprox is used solely for an exact equality proof); no novelty claim of gate function quotient generally. Concrete implementation raw_latent_gate_quotient.py uses raw_latent_certified and raw_latent_shared_candidates modules, exports feature_quotient, quotient_best, quotient_relation, score_with_quotient, explicit span_bank_provider, regression. All code executed on attached read-only Dot cloud via Python -B, no paid GPU/user PC writes.

Raw result:

{
  "fit": {
    "groups": [
      [
        0
      ],
      [
        1
      ],
      [
        2
      ],
      [
        3
      ],
      [
        4
      ],
      [
        5
      ],
      [
        6
      ],
      [
        7
      ],
      [
        8
      ],
      [
        9
      ],
      [
        10
      ],
      [
        11
      ],
      [
        12
      ],
      [
        13
      ],
      [
        14
      ],
      [
        15
      ],
      [
        16
      ],
      [
        17
      ]
    ],
    "group_labels": [
      [
        "incumbent"
      ],
      [
        [
          "boundary",
          1,
          0
        ]
      ],
      [
        [
          "boundary",
          1,
          2
        ]
      ],
      [
        [
          "boundary",
          3,
          1
        ]
      ],
      [
        [
          "boundary",
          3,
          3
        ]
      ],
      [
        [
          "boundary",
          4,
          2
        ]
      ],
      [
        [
          "boundary",
          4,
          4
        ]
      ],
      [
        [
          "follow0",
          0,
          3
        ]
      ],
      [
        [
          "read",
          0,
          2
        ]
      ],
      [
        [
          "read",
          0,
          4
        ]
      ],
      [
        [
          "read-rel0.0",
          0,
          1
        ]
      ],
      [
        [
          "read-rel0.0",
          0,
          3
        ]
      ],
      [
        [
          "read-source0",
          0,
          1
        ]
      ],
      [
        [
          "read-source0",
          0,
          3
        ]
      ],
      [
        [
          "write",
          0,
          1
        ]
      ],
      [
        [
          "write",
          0,
          3
        ]
      ],
      [
        [
          "write-source0",
          0,
          1
        ]
      ],
      [
        [
          "write-source0",
          0,
          3
        ]
      ]
    ],
    "quotient": {
      "candidate_count": 18,
      "roles_seen": 7,
      "roles_differing": 7,
      "roles_abstract": 7,
      "role_contexts": 242,
      "unique_tree_den_pairs": 24,
      "gate_evaluations": 760,
      "signature_items": 4356,
      "groups": 18,
      "eliminated_score_replays": 0
    },
    "candidate_count": 18,
    "exact_best": 1,
    "equality_old_even_bounded": [],
    "options_full": 1158,
    "options_quotient": 1158,
    "active_pairs_full": 6210,
    "active_pairs_quotient": 6210,
    "times": {
      "full": [
        0.1442444050044287,
        0.19710443798976485,
        0.16115217200422194
      ],
      "quotient": [
        0.1424580849998165,
        0.13780406600562856,
        0.14670023499638774
      ]
    }
  },
  "unseen_names": {
    "groups": [
      [
        0,
        1,
        2,
        3,
        4
      ],
      [
        5
      ],
      [
        6
      ],
      [
        7
      ],
      [
        8
      ],
      [
        9
      ],
      [
        10
      ],
      [
        11
      ],
      [
        12
      ],
      [
        13
      ],
      [
        14
      ],
      [
        15
      ],
      [
        16
      ],
      [
        17
      ]
    ],
    "group_labels": [
      [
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
        ]
      ],
      [
        [
          "boundary",
          4,
          2
        ]
      ],
      [
        [
          "boundary",
          4,
          4
        ]
      ],
      [
        [
          "follow0",
          0,
          3
        ]
      ],
      [
        [
          "read",
          0,
          2
        ]
      ],
      [
        [
          "read",
          0,
          4
        ]
      ],
      [
        [
          "read-rel0.0",
          0,
          1
        ]
      ],
      [
        [
          "read-rel0.0",
          0,
          3
        ]
      ],
      [
        [
          "read-source0",
          0,
          1
        ]
      ],
      [
        [
          "read-source0",
          0,
          3
        ]
      ],
      [
        [
          "write",
          0,
          1
        ]
      ],
      [
        [
          "write",
          0,
          3
        ]
      ],
      [
        [
          "write-source0",
          0,
          1
        ]
      ],
      [
        [
          "write-source0",
          0,
          3
        ]
      ]
    ],
    "quotient": {
      "candidate_count": 18,
      "roles_seen": 7,
      "roles_differing": 7,
      "roles_abstract": 7,
      "role_contexts": 242,
      "unique_tree_den_pairs": 24,
      "gate_evaluations": 760,
      "signature_items": 4356,
      "groups": 14,
      "eliminated_score_replays": 4
    },
    "candidate_count": 18,
    "exact_best": 5,
    "equality_old_even_bounded": [
      1,
      2,
      3,
      4
    ],
    "options_full": 1158,
    "options_quotient": 1158,
    "active_pairs_full": 6396,
    "active_pairs_quotient": 4896,
    "times": {
      "full": [
        0.15596161899156868,
        0.15470085501146968,
        0.13932233599189203
      ],
      "quotient": [
        0.12477485799172428,
        0.12643021300027613,
        0.10869773000013083
      ]
    }
  }
}

**Independent critic PASS.** Actual RawSpanBank v1 role grammar, observed features and full Boolean domains, binary node IDs from all lengths to H/H−1 and follow depths 0..D−1 verified. Score-only final transition omission valid. Unknown role full tree, conservative non-gate metadata, group-aware minimum-index tie and equality proof all sound. Provider equality remains scoped to exact implementation digest/config, corpus/reset and consumer; spec string alone insufficient. Architecture's RawRelations is a different factory. No further benchmark needed.
