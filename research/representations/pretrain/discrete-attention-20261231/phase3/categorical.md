# Quantized causal program against a freely learned lexical residual

Regime: deterministic observable causal cells z(h). Frozen positive normalized p and arbitrary normalized q; neither future z nor p/q programs may change when choosing their output mixture. For integer denominator D, fit (m0 p + mQ q + m_y)/D at each cell, m0≥1, mQ≥0, all category tickets nonnegative, total D. This contains lexical-only mQ=0. For fixed m0,mQ define a_i=m0 p_i+mQ q_i. The k-th lexical ticket for y contributes sum over observations y_i=y of log(1+1/(a_i+k−1)), a nonnegative nonincreasing sequence. A max heap picks the remaining D−m0−mQ largest marginals, respecting their prefix order (exchange proof). Maximizing across feasible m0,mQ gives a raw likelihood maximizer in the stated finite class. Independent rows with unit entry costs and max C entries select C greatest positive gains. If a cell optimum with k>0 has no rows, use default. Coupled byte/latency costs or jointly changed transitions are outside theorem. This is not a claim of novelty about discrete resource allocation. Estimated ranks use binary64; controls compare exact finite search of options using double replay, not interval certification.

Experiment preregistered in direction/implementation before receiving previous KMP-only development scores. Inputs: unlabelled original CLUTRR train 335 raw episode documents, 65,436 bytes including final raw output concatenated, with BOS at each episode; humans supplied no flags/labels to trainer. Source fixed by preceding true-raw KMP train-only search. One preceding raw byte as visible cell, quarter precision D=4, C=23 matching former KMP occupied-cell count (this is capacity matching, not a universal threshold); common BOS-aware interpolated WB2. KMP program continues on all history independent of chosen row; when no program prediction, q=p. Full training results below. First assembly KMP program required 13.125s previous CPU search; not included in readout fit seconds, must be charged unless reused. Serialization prices are illustrative: gzip file bytes do not include inference kernels/table lookup and differ from MDL universal code. Prior KMP pure residual used two source-dependent classes (alignment distinction); hence no direct nesting of THAT earlier artifact in this 1 raw-byte gate. These new two models are nested in each other. CPU fits only; independent development not untouched official final; no quality claim for downstream reasoning or accelerators.

```json
[
  {
    "name": "lex",
    "diag": {
      "occupied_contexts": 71,
      "stored_cells": 16,
      "cells_using_native": 0,
      "empirical_lexical_sites": 18,
      "fit_gain_nats_float": 3.0061665181225243
    },
    "source": null,
    "bg": 97513.09180106851,
    "nll": 97510.08563455039,
    "bpb": 2.149845910227153,
    "seconds": 0.41769731999374926,
    "bytes": 41734,
    "gzip_bytes": 10759,
    "sha": "ff897a623e1e65cf89165cdc2545c0b6a79c84a73f25c16cccc8158cf814c5ef"
  },
  {
    "name": "joint",
    "diag": {
      "occupied_contexts": 71,
      "stored_cells": 18,
      "cells_using_native": 3,
      "empirical_lexical_sites": 18,
      "fit_gain_nats_float": 98.08804564013518
    },
    "source": {
      "delimiters": [
        101
      ],
      "slots": 3,
      "write": [
        [
          "h",
          1
        ],
        [
          "h",
          1
        ],
        [
          "h",
          0
        ]
      ],
      "read": [
        "g",
        [
          "h",
          0
        ],
        [
          "h",
          0
        ]
      ]
    },
    "bg": 97513.09180106851,
    "nll": 97415.00375542838,
    "bpb": 2.1477496000081953,
    "seconds": 0.7977794110047398,
    "bytes": 41853,
    "gzip_bytes": 10833,
    "sha": "affd9f79c342e8c6bc51cd5fd810066563244572d0d9abdac2387541a14a8b36"
  }
]
```

Marginal trained program gain over independently re-optimized lexical-only = 95.0818791220081 nats (17.14676943596562 equivalent bytes), versus +119 literal canonical JSON bytes and +74 compressed bytes. Under either packaging the small one-pass training improvement alone cannot pay for the source. This does NOT prove no worth on longer streams. Call count with max positive? Current code can retain numerical tie cells; any mq for q=p or no active source should be canonicalized for a fair size charge if implemented. Original evidence/rows/serialized files retained unchanged.

Corrective caveat for earlier conditional residual: description_charge=True filters raw-optimal candidates by measured serialized cost; it does NOT optimize over all penalized choices. Frozen CLUTRR KMP left it False and reported code-price separately.
