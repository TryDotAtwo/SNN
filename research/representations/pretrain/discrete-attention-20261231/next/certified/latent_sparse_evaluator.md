# Exact likelihood from sparse edits to a shared finite evidence graph

Scope: finite raw-byte document, one normalized finite-branching joint kernel per consumed byte, complete latent state (including parser and persistent bank), fixed common start and terminal acceptance. Different candidate states share a vertex only under a proved common identity/semantics. A finite explicit union of candidate support graphs is a prerequisite, not free. Initial and terminal changes can be represented by edges. A compact arbitrary program can encode #SAT by drawing n fair bits and accepting a final observed yes iff a Boolean formula holds; exact likelihood then #SAT/2^n. No universal cheap expansion claim.

## Sparse signed exact finite difference and a shared radius

Let B be the nonnegative substochastic baseline edge matrix of an acyclic evidence DAG, W_e the exact candidate matrix on the same union DAG, Δ_e=W_e−B (include all changed normalized edge masses and new/deleted arcs, not just parameter occurrence labels). Let H=(I−B)^−1 be the finite common path sum, H_e=(I−W_e)^−1. Row α is fixed initial mass, column ρ the terminal acceptance. Likelihood Z_e=αH_eρ. H need not be materialized. The exact resolvent identity H_e=H+HΔ_eH_e yields

Z_e−Z_0=αHΔ_eHρ + αHΔ_e HΔ_eH_eρ
          = Σ_{h>=1} αH(Δ_eH)^hρ.

This is a finite algebraic sum, not a linear approximation assumption. If support is an antichain along possible marked edge paths, the order-one term is exact, regardless of number of occurrences. In particular all support in one byte layer is sufficient; no special input identity. Otherwise choose a candidate group G and D(v,w)≥max_{e in G}|Δ_e(v,w)|, a nonnegative suffix upper u≥H_eρ, pointwise all e. Set g=αH, beta=Hρ, b=HDu. Then

L_e = sum_{i=(v,w) in support e} g(v) Δ_e(i) beta(w),
R_e = sum_{i=(v,w) in support e} g(v) |Δ_e(i)| b(w),

gives Z_e in [Z_0+L_e−R_e,Z_0+L_e+R_e]. If all deltas have one sign, the exact second-order remainder is nonnegative; also ordinary path monotonicity gives Z_e≥Z_0 for nonnegative edits and ≤Z_0 for nonpositive edits. Intersect with valid evidence range. Proof uses the resolvent identity and entrywise domination of nonnegative factors. Since H never materialized, baseline forward/backward and shared D/u/b construction require O(E+Σ_e m_e) arithmetic/edge operations from explicit union DAG and certified sparse support, plus rank bookkeeping. Group envelope can be computed from sparse deltas, including unchanged baseline weight on non-edited arcs; exact edit extraction/validation charged. For nonuniform initial/final edits, add explicit source/sink edges. If support not certified, direct replay.

For a row with lower c_i≤W_e(i)≤h_i and substochastic remaining mass, backward suffix upper at v is

u_v = Σ_i c_i u_{dest(i)} + min(Σ_i(h_i−c_i)u_{dest(i)}, (1−Σ_i c_i) max_i u_{dest(i)}).

Empty successor max=0. Terminal acceptance∈[0,1] at sinks; any internal termination must be counted as row probability or explicit terminal sink. This is valid even when per-row upper envelope combines incompatible candidates: each actual residual row is constrained both by component caps and remaining mass. Exact arithmetic or outward-rounded arithmetic required; simple floating subtraction never a certificate.

Optional all-order exact sparse event DAG: each modified occurrence i=(tail_i,head_i) with delta d_i sorted topologically. Shared transfer h_{ji}=H(head_j,tail_i), g_i=g(tail_i), s_i=beta(head_i). f_i=d_i(g_i+Σ_{j<i}f_j h_{ji}); Z_e=Z_0+Σ_i f_i s_i. This groups marked paths by last delta. It works with multiple parallel edges or a consolidated sum and with created/deleted support. Shared H transfer rows can be lazily built from distinct modified destinations. Dense transfer table cost O(q(E+V)) setup and O(qV) memory for q constructed rows, candidate pair products O(Σm_e²); not always preferable. Nonnegative alternative C=min over candidates, R=W_e−C gives a monotone marked expansion and exact omitted order mass bound but can make every candidate residual dense when union of distinct edits broad.

Strong exact comparator: shared baseline alpha/beta, replay only byte layers from earliest through latest changed edge, take final dot with unchanged suffix. Charge fixed prefix/suffix preparation, dot, support scan and initial/final memory. Sparse interval certificates may eliminate competitors without even the reduced replay; no claim they beat it universally. For several independently reset documents, retain each Z_{0,d}; common summands do not cancel through products/logs. Compare exact products of per-document certified intervals, or certified outward log-sums. Strict lower>all rival uppers or declared exact tie rank proves winner. No-op included. Winning exact score is a stronger output than identity alone; requesting all scores stronger still.

## Partial latent expansion

An antichain of first unresolved prefixes need not be enumerated by histories: in the partial DAG, stop all outgoing arcs at any unresolved full-state vertex. Complete paths reaching an accepting terminal are exact; every remaining compatible path hits its first unresolved vertex once. Aggregate alpha_e(v) over the disjoint prefix histories reaching each such sink. If L_v,U_v bound the true continuation likelihood per candidate group, then

P_e^in + Σ_F alpha_e(v)L_v ≤ P_e(full) ≤ P_e^in + Σ_F alpha_e(v)U_v.

Set unresolved sink terminal weights to L_v and U_v in separate nonnegative partial DAGs; the shared sparse signed evaluator above bounds both, yielding a safe final interval. U=1 is always valid for normalized continuation, often too weak on long documents. If known per-step row mass caps for the remaining actual bytes, multiply them (outward). Monotone nested expansion holds for envelope bounds consistent with the transition law; otherwise intersect successive valid intervals. Every missing candidate state/transition charged at a frontier; changing state identities may require union graph expansion. Approximate merging not silently exact. For frontier refinement only the mass through its first unresolved sink can alter that continuation term; a certified upper bound on that mass times U−L caps possible interval reduction. If less than needed to resolve a chosen overlap, refining that part alone cannot settle the comparison. No prior-free expected value or universal cheap closure. Price expansion, kernel execution, state construction, merging/checks, graph/circuit memory and precision; preserve feasible exact replay fallback (or state clearly no proof).

## Prior-free exact contender allocation

Once independent closed intervals [L_i,U_i] for scores are the only available evidence (plus exact queries), compare the ordered pairs (score, fixed unique tie priority). Known exact nonnegative additive query costs c_i. Point intervals already exact. Rank-only certificate asks for winner identity, not exact value. For actual winner w, every rival j with U_j ranked above actual w is mandatory in any certificate that relies only on interval Cartesian-product knowledge. If w queried, these rivals plus w suffice and are minimum. If w can remain unqueried, then its initial L_w ranks above every actual rival, hence w must be the unique initial largest-lower candidate a (use total tie order). Such a certificate has to query exactly rivals whose initial upper ranks above L_a, and those queries suffice when actual rivals rank below L_a.

Policy A queries unqueried nonpoint intervals in decreasing upper-rank order, stops as soon as best lower dominates every competing upper. It queries no rival whose U rank is lower than actual w (it would know w first), only mandatory rivals plus possibly w. If w is required to be queried, A is optimal. Policy B similarly queries in decreasing U but withholds a until other options exhausted; if a can be a certified unqueried winner, B attains the optimum of that branch. Otherwise B may cost more but A covers optimum. Thus min(realized cost A,B)=OPT in this explicitly independent interval verification model. Both deterministic policies can be interleaved by the smallest next cumulative virtual cost (including proposed next query, each policy counts even cached replies). Cache each actual answer once. The policy of final cost C*=min has an available next virtual cumulative cost≤C* throughout; no other policy's virtual charge exceeds C* until one completes. Actual cost≤sum virtual≤2 OPT. This works with indivisible queries when exact costs truly known. If costs are conservative upper bounds, guarantee only in that declared ledger, not wall time. No use of invented prior. Independent interval relaxation may be weak compared to a coupled evaluator. Different tie/task (all minimizers, real value) changes comparator; no extension claimed. For exact winner value in addition to identity, queried-w branch mandatory unless already a point; decreasing upper suffices in this model.

Prior art: Vlasselaer et al., Anytime Inference in Probabilistic Logic Programs with TP-Compilation, IJCAI 2015 (https://ijcai.org/proceedings/2015/263) and Deterministic Anytime WMC, CP 2024 (https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.CP.2024.10) establish anytime hard probability bounds by partial compilation/search. Kimmig, Van den Broeck and De Raedt, Algebraic Model Counting (https://doi.org/10.1016/j.jal.2016.11.031), semiring structure. Chaplick et al., Query Minimization under Stochastic Uncertainty (https://users.ime.usp.br/~mslima/latin-stochastic-queries.pdf), and Round-Competitive Algorithms for Uncertainty Problems with Parallel Queries (https://arxiv.org/abs/2101.05032), distinguish value/identity and verification-competitive interval queries. The above finite linear algebra and query certificate are constructive adaptations; no broad novelty claim against these literatures.

## Resource and reproducibility

Exact integer test uses per-byte denominator D. After T layers, all likelihoods share D^T. A baseline/candidate row mass <=D, shared abs-delta envelope row sum <=2KD. Thus suffix upper mantissa <=D^{remaining}, b<=2KT D^{remaining}, radius <=4KT²D^T. Exact signed closure expansion absolute bound grows at most (3D)^T for each candidate, charging O(T log D + log(KT)) bits in these controls. Noncommon rational denominators may increase arithmetic size; use exact rational or certified dyadic interval arithmetic and charge actual bit costs. BigInt operation counts are not CPU FLOPs or GPU rates. Full model state extraction, compiling candidate supports, external data reads, final accepted checkpoint materialization, downstream quality and GPU peak buffer/traffic are absent from toy measurement; in actual selector price them. Structural row/edge and arithmetic counters reported separately; certified setup can dominate. Use previous feasibility guard/race, not unbounded hidden speculative work.

Hosted exact verifier on 1,225 complete candidate scores compared full replay, suffix-window replay, signed bound and signed all-order closure. Included zero→positive, positive→zero, mixed and repeated edits, resets and exact ties. 654 partial-frontier candidate/refinement checks pass using declared observed row-mass bound, no hidden full score. Independent interval certificate tested exhaustively 4,000 cases with 3 candidates, endpoints/scores 0,1,2, diverse exact costs, observed worst ratio 2. Fixed synthetic workload sweep; xorshift32 deterministic data, all declared parameter occurrences edited, integer normalization completed on unobserved bytes. No real LM/GPU quality claim.

Measured three repetitions after warmup in hosted V8; timing includes all three paths' support maps, common setup, selection, exact winner score and fallback, excludes common generated input and separate independent check. 

{
  "checks": {
    "tests": 1225,
    "closure": 1225,
    "zeroCuts": 940,
    "raceN": 4000,
    "worst": 2,
    "partialChecks": 654
  },
  "bench": [
    {
      "spec": [
        24,
        16,
        4,
        32,
        2,
        "localized"
      ],
      "edges": 1536,
      "candidates": 97,
      "support": 3072,
      "direct": {
        "edgeVisits": 148992,
        "sparseVisits": 3072,
        "rowVisits": 37248,
        "bigMuls": 148992,
        "bigAdds": 150544,
        "rankCompares": 96,
        "queryCount": 0
      },
      "window": {
        "edgeVisits": 9216,
        "sparseVisits": 3072,
        "rowVisits": 1920,
        "bigMuls": 10752,
        "bigAdds": 10752,
        "rankCompares": 96,
        "queryCount": 0
      },
      "cert": {
        "edgeVisits": 4608,
        "sparseVisits": 6144,
        "rowVisits": 1536,
        "bigMuls": 18832,
        "bigAdds": 16241,
        "rankCompares": 192,
        "queryCount": 0
      },
      "exactInitial": 97,
      "distinctReplayQueries": 0,
      "structuralRatio": 15.40625,
      "mulRatio": 7.911639762107052,
      "windowMulRatio": 0.5709430756159728,
      "medianMs": {
        "all": 48,
        "window": 4,
        "cert": 6
      },
      "rawMs": {
        "all": [
          48,
          47,
          48
        ],
        "cert": [
          6,
          6,
          6
        ],
        "window": [
          4,
          4,
          4
        ]
      }
    },
    {
      "spec": [
        64,
        24,
        4,
        32,
        4,
        "localized"
      ],
      "edges": 6144,
      "candidates": 513,
      "support": 12288,
      "direct": {
        "edgeVisits": 3151872,
        "sparseVisits": 12288,
        "rowVisits": 787968,
        "bigMuls": 3151872,
        "bigAdds": 3164184,
        "rankCompares": 512,
        "queryCount": 0
      },
      "window": {
        "edgeVisits": 61440,
        "sparseVisits": 12288,
        "rowVisits": 13824,
        "bigMuls": 73728,
        "bigAdds": 73728,
        "rankCompares": 512,
        "queryCount": 0
      },
      "cert": {
        "edgeVisits": 18432,
        "sparseVisits": 24576,
        "rowVisits": 6144,
        "bigMuls": 75288,
        "bigAdds": 65049,
        "rankCompares": 1024,
        "queryCount": 0
      },
      "exactInitial": 513,
      "distinctReplayQueries": 0,
      "structuralRatio": 80.40625,
      "mulRatio": 41.864201466369146,
      "windowMulRatio": 0.9792795664647752,
      "medianMs": {
        "all": 1033,
        "window": 26,
        "cert": 26
      },
      "rawMs": {
        "all": [
          1033,
          1033,
          1025
        ],
        "cert": [
          26,
          25,
          28
        ],
        "window": [
          26,
          26,
          26
        ]
      }
    },
    {
      "spec": [
        24,
        16,
        4,
        32,
        32,
        "scattered"
      ],
      "edges": 1536,
      "candidates": 65,
      "support": 3072,
      "direct": {
        "edgeVisits": 99840,
        "sparseVisits": 3072,
        "rowVisits": 24960,
        "bigMuls": 99840,
        "bigAdds": 100880,
        "rankCompares": 64,
        "queryCount": 0
      },
      "window": {
        "edgeVisits": 100224,
        "sparseVisits": 3072,
        "rowVisits": 24672,
        "bigMuls": 101248,
        "bigAdds": 101248,
        "rankCompares": 64,
        "queryCount": 0
      },
      "cert": {
        "edgeVisits": 69760,
        "sparseVisits": 8189,
        "rowVisits": 19978,
        "bigMuls": 84672,
        "bigAdds": 82049,
        "rankCompares": 507,
        "queryCount": 43
      },
      "exactInitial": 1,
      "distinctReplayQueries": 43,
      "structuralRatio": 1.305789006096378,
      "mulRatio": 1.1791383219954648,
      "windowMulRatio": 1.1957671957671958,
      "medianMs": {
        "all": 31,
        "window": 33,
        "cert": 28
      },
      "rawMs": {
        "all": [
          31,
          31,
          31
        ],
        "cert": [
          28,
          28,
          28
        ],
        "window": [
          33,
          33,
          33
        ]
      }
    },
    {
      "spec": [
        48,
        24,
        4,
        32,
        128,
        "scattered"
      ],
      "edges": 4608,
      "candidates": 257,
      "support": 9216,
      "direct": {
        "edgeVisits": 1184256,
        "sparseVisits": 9216,
        "rowVisits": 296064,
        "bigMuls": 1184256,
        "bigAdds": 1190424,
        "rankCompares": 256,
        "queryCount": 0
      },
      "window": {
        "edgeVisits": 1147584,
        "sparseVisits": 9216,
        "rowVisits": 285744,
        "bigMuls": 1153728,
        "bigAdds": 1153728,
        "rankCompares": 256,
        "queryCount": 0
      },
      "cert": {
        "edgeVisits": 774720,
        "sparseVisits": 24579,
        "rowVisits": 201654,
        "bigMuls": 821472,
        "bigAdds": 813665,
        "rankCompares": 2439,
        "queryCount": 171
      },
      "exactInitial": 1,
      "distinctReplayQueries": 171,
      "structuralRatio": 1.4881178237140005,
      "mulRatio": 1.4416267383428771,
      "windowMulRatio": 1.4044641813719763,
      "medianMs": {
        "all": 382,
        "window": 375,
        "cert": 272
      },
      "rawMs": {
        "all": [
          382,
          383,
          382
        ],
        "cert": [
          272,
          272,
          273
        ],
        "window": [
          375,
          375,
          375
        ]
      }
    },
    {
      "spec": [
        48,
        24,
        4,
        32,
        384,
        "scattered"
      ],
      "edges": 4608,
      "candidates": 769,
      "support": 9216,
      "direct": {
        "edgeVisits": 3543552,
        "sparseVisits": 9216,
        "rowVisits": 885888,
        "bigMuls": 3543552,
        "bigAdds": 3562008,
        "rankCompares": 768,
        "queryCount": 0
      },
      "window": {
        "edgeVisits": 3021888,
        "sparseVisits": 9216,
        "rowVisits": 754320,
        "bigMuls": 3040320,
        "bigAdds": 3040320,
        "rankCompares": 768,
        "queryCount": 0
      },
      "cert": {
        "edgeVisits": 2017248,
        "sparseVisits": 24612,
        "rowVisits": 512344,
        "bigMuls": 2072184,
        "bigAdds": 2064889,
        "rankCompares": 8234,
        "queryCount": 512
      },
      "exactInitial": 1,
      "distinctReplayQueries": 512,
      "structuralRatio": 1.7377844526122423,
      "mulRatio": 1.7100566358971983,
      "windowMulRatio": 1.467205614945391,
      "medianMs": {
        "all": 1133,
        "window": 977,
        "cert": 674
      },
      "rawMs": {
        "all": [
          1142,
          1133,
          1132
        ],
        "cert": [
          674,
          674,
          674
        ],
        "window": [
          976,
          977,
          977
        ]
      }
    },
    {
      "spec": [
        48,
        24,
        4,
        32,
        16,
        "recurrent"
      ],
      "edges": 4608,
      "candidates": 33,
      "support": 9216,
      "direct": {
        "edgeVisits": 152064,
        "sparseVisits": 9216,
        "rowVisits": 38016,
        "bigMuls": 152064,
        "bigAdds": 152856,
        "rankCompares": 32,
        "queryCount": 0
      },
      "window": {
        "edgeVisits": 156672,
        "sparseVisits": 9216,
        "rowVisits": 38016,
        "bigMuls": 157440,
        "bigAdds": 157440,
        "rankCompares": 32,
        "queryCount": 0
      },
      "cert": {
        "edgeVisits": 115200,
        "sparseVisits": 24768,
        "rowVisits": 36864,
        "bigMuls": 158376,
        "bigAdds": 150345,
        "rankCompares": 223,
        "queryCount": 22
      },
      "exactInitial": 1,
      "distinctReplayQueries": 22,
      "structuralRatio": 1.1270358306188926,
      "mulRatio": 0.9601454765873617,
      "windowMulRatio": 0.9940900136384301,
      "medianMs": {
        "all": 49,
        "window": 53,
        "cert": 56
      },
      "rawMs": {
        "all": [
          50,
          49,
          49
        ],
        "cert": [
          56,
          56,
          56
        ],
        "window": [
          53,
          53,
          53
        ]
      }
    },
    {
      "spec": [
        96,
        24,
        4,
        32,
        16,
        "recurrent"
      ],
      "edges": 9216,
      "candidates": 33,
      "support": 18432,
      "direct": {
        "edgeVisits": 304128,
        "sparseVisits": 18432,
        "rowVisits": 76032,
        "bigMuls": 304128,
        "bigAdds": 304920,
        "rankCompares": 32,
        "queryCount": 0
      },
      "window": {
        "edgeVisits": 313344,
        "sparseVisits": 18432,
        "rowVisits": 76032,
        "bigMuls": 314112,
        "bigAdds": 314112,
        "rankCompares": 32,
        "queryCount": 0
      },
      "cert": {
        "edgeVisits": 230400,
        "sparseVisits": 49536,
        "rowVisits": 73728,
        "bigMuls": 316200,
        "bigAdds": 300105,
        "rankCompares": 223,
        "queryCount": 22
      },
      "exactInitial": 1,
      "distinctReplayQueries": 22,
      "structuralRatio": 1.1270358306188926,
      "mulRatio": 0.9618216318785578,
      "windowMulRatio": 0.9933965844402277,
      "medianMs": {
        "all": 102,
        "window": 109,
        "cert": 115
      },
      "rawMs": {
        "all": [
          101,
          102,
          102
        ],
        "cert": [
          114,
          116,
          115
        ],
        "window": [
          109,
          108,
          109
        ]
      }
    }
  ]
}

**Independent critic:** PASS on signed finite-DAG identity, radius, row bounds, fixed tie and endpoint verification; O(E+total support) assumes sparse forward/backward passes and known verified support, no free H or coupling claim.
