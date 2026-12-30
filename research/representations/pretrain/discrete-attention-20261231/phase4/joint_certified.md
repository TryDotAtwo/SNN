# Certified raw joint birth, including the actual byte-rounded model cost

## Semantics and decision
This verifies training's actual observed bipartite gate/decoder graph; it is NOT the latent-boundary whole-segment model. Each row (z,v,y,p) uses strict-prefix frozen positive background probability p, observed causal gate key z, native proposal value v, and observed raw byte y. Gate j(z)∈{0,...,D−1}; decoder f(v)=a byte or OFF. If v absent, f OFF, or j=0, predicted probability p (ratio1); otherwise P=(1−j/D)p+(j/D)1[y=a]. All future state trajectories fixed independent of gate/decoder updates. If changed readout changes future state or segmentation posterior, this factorization does NOT apply; replay joint law. Source syntax fixed from training's proposal. No new source search.

Exact objective relative background: product of per-edge likelihood ratios times 2^{−actual code bits}. For each observed edge (z,v) with N rows and j>0,a active,

R(j,a)=((D−j)/D)^N × ∏_{i:y_i=a}(1+j/((D−j)p_i)).

Nonmatching common factor and grouped identical p multiplicities computed once. Nonmatching unobserved label on all rows of v never improves over OFF with nonnegative code cost. Sparse bonus representation uses matching labels actually on each edge, default base for absent label, not a dense D×all global labels matrix; all base/cache/row indexing and actual big-integer arithmetic charged. If p_i is an outward interval, matching boost decreasing in p gives exact rational lower/upper. For comparing any two local (j,a) choices, shared p per row cancels better via positive linear-fractional ratio P_new(p)/P_old(p); extrema at p interval endpoints. No hidden log tolerance.

Sound OFF dominance: with all changes to one variable while neighbors fixed, all other factors/code costs cancel. If product over its independent neighboring variable domains of per-edge maximum active/off ratio ≤2^{b_saved}, where b_saved is a proved lower bound on actual bits saved by turning this variable OFF in every feasible context, replacing by OFF never worsens objective (prefer OFF on tie). Repeat with restricted domains; any assignment using earliest removed label has a replacement in still-admissible domain, so global maximum including all-off preserved. This does not preserve every suboptimal score or necessarily best active model after pruning if a dominated active collapses to all-off. No global resource constraint making OFF infeasible. For ideal additive code b_saved=variable bits. For unit-m padded code m ceil(B/m), removing b bits while active code remains saves at least m floor(b/m); treating collapse to all-off separately requires actual off encoding no more expensive than this guarantee. Actual absent optional module has zero additional bytes, positive header, so valid. Using ideal 11-bit gate saving for byte-padded code would be invalid; use 8, decoder16.

Exact reduced solver: enumerate actual gate Cartesian product (user resource cap can refuse, never treat partial enumeration as exact). Given gates, independent decoder factors are product over neighboring edges times 2^{−decoder bits}. Ideal additive optimum chooses each independently. Actual padding depends only on total linear bit residue mod m and whether a decoder active; keep maximum linear objective and witness for each residue/active flag by max-times DP over decoder variables; combine residues with fixed gate+header bits, apply exact padding factor. Codec requires active gate and decoder tables both nonempty; all-off evaluated separately. This preserves global optimum for declared finite domains and cost, not universal architecture. For actual constant16 decoder bits and m=8 residue is zero, though generic solver handles arbitrary costs. Tie preference OFF; all comparisons exact rational.

Numerical LP certificate, if needed on larger graphs: choose ANY positive exact rational scales m_{v,e}(a)>0. Reparameterization identity
S(a)=∏_v [C_v(a_v)∏_{e∋v}m_{v,e}(a_v)] × ∏_(u,v)e [R_e(a_u,a_v)/(m_{u,e}(a_u)m_{v,e}(a_v))].
Product of each independent factor maximum is rigorous upper for ideal multiplicative objective (header/extra padding may be ignored for an upper). A numeric log-domain message λ may suggest any finite positive rational near exp λ; no approximation accuracy, dual feasibility or log sign assumption for correctness, only tightness affected. Same exact scale used numerator/denominator. Interval upper R safe. No LP run was necessary for actual graph; generic code algebra tested. Physical bit size/preprocessing/precision charged.

## Actual independent result (TRAIN only; fixed preinstalled codec ABI)
Use existing permitted 335 raw CLUTRR train documents, 65,436 bytes. Independent exact BOS-aware order2 Witten–Bell/KT integer count reconstruction and native causal KMP source trace for training's fixed delimiter101 (e), latest-span write (h1,h1)→h0, read(h0,h0), slots3, proper suffix-prefix continuation across past raw bytes. No raw data copied to artifact. Background p_i exact rational; output trace uses past only. Input fixture JSON has docs_base64 and is provided to reproducer, not committed here.

2,935 nonabsent source rows, 49 gate keys/36 decoder keys, 332 observed graph edges, 1,389 exact distinct (edge,y,p) rows. 2,835 sparse matching bonus entries vs 32,528 potential dense matrix entries (not total memory byte claim). Selected training checkpoint j(101)=j(114)=1, f(32)=32,f(93)=9,f(108)=108. Exact ratio numerator3914 bits/denominator3802 bits; display raw 77.48754335260446 nats=111.79089452547102 bits. Integer comparisons prove 2^111 < ratio < 2^112; no float sign.

Codec active cost: header/table counts19 + source syntax index21 + 2 gate records×11 + 3 decoder records×16 =110 linear bits, padded 14 bytes=112 bits. Shared preinstalled descriptor assumed; if fresh receiver needs decoder ABI/runtime/background costs, charge them additionally. Exact ideal OFF pruning retained 192 gate assignments, all exhausted: global best including absence is exactly reported candidate, ideal net +1.7908945 bits. Padded-safe OFF pruning used gate guaranteed saved8 and decoder16, retained 1,536 gate choices, exhausted all. Global best over entire declared gate-grid/byte-decoder domain INCLUDING optional absence is all-off; no active padded candidate yields a strict gain. Best active among surviving domains is the same 112-bit candidate, net negative (display −0.14494087 nats≈−0.2091 bits). Do not claim ideal optimum alone implies this padded conclusion; explicit padded-domain certificate needed. Do not claim this is best active among pruned original suboptimal candidates; global optimum absence proved. If comparison baseline is a mandatory separately serialized one-byte OFF marker, incremental active cost 112−8=104 bits, selected candidate clearly gives a strict gain instead; comparator matters. If codec stores one-bit off in larger bitstream, cost different again. No quality/unseen claim; fixed-source code-grid scientific result.

CPU timings on attached free Dot cloud, no paid GPU: actual independent raw+base prep .101s, exact factor .051s, ideal prune .030s/solve .356s, padded prune .016s/solve3.051s (single rerun; not extrapolation). Full big-int operations actual billed; no hardware throughput claim. Padded domain expansion was small enough on this actual input, not assumed generally. No arbitrary search cutoff affected final proof.

Verifier controls: 18,295 independent exact full assignment comparisons and 19,768 interval-factor/arbitrary-positive-message upper checks on 36 tiny generated graphs, explicit varied serialization rounding; brute oracle validates actual code/rounding semantics, not model quality. Source joint_certified.py; generic Graph, exact padded/ideal solver, independent actual_rows, actual_regression and exact_controls. Training already owns numeric joint optimizer/LP; no duplicate LP/search over other sources. Parent coordinates publication.

{
  "controls": {
    "exact_assignment_controls": 18295,
    "interval_dual_controls": 19768,
    "graphs": 36
  },
  "actual": {
    "raw_docs": 335,
    "raw_bytes": 65436,
    "active_source_rows": 2935,
    "Z": 49,
    "V": 36,
    "edges": 332,
    "unique_rows": 1389,
    "dense_factor_entries": 32528,
    "sparse_bonus_entries": 2835,
    "prep_s": 0.10118577400862705,
    "factor_s": 0.05086765199666843,
    "reported_candidate": {
      "raw_nats": 77.48754335260446,
      "num_bits": 3914,
      "den_bits": 3802,
      "greater_than_pow2": {
        "89": true,
        "104": true,
        "109": true,
        "110": true,
        "111": true,
        "112": false
      }
    },
    "ideal": {
      "prune": {
        "passes": 3,
        "tests": 536,
        "pruned": 469,
        "min_optimistic_slack_log_display": 0.25954257518090085
      },
      "prune_s": 0.029760165998595767,
      "domains": [
        60,
        47
      ],
      "gate_sizes": {
        "32": 3,
        "101": 4,
        "114": 4,
        "115": 4
      },
      "value_sizes": {
        "32": 2,
        "91": 2,
        "93": 4,
        "97": 2,
        "100": 2,
        "108": 2,
        "109": 2,
        "114": 2,
        "115": 2
      },
      "solve_s": 0.3558222869905876,
      "stats": {
        "gate_assignments": 192,
        "visited": 192,
        "decoder_factor_products": 3820,
        "residue_combinations": 7258,
        "z_active_variables": 4,
        "v_active_variables": 9
      },
      "solution": {
        "best_global_including_off": {
          "score_log_display": 1.241353491010159,
          "raw_log_display": 77.48754335260446,
          "raw_bits_display": 111.79089452547102,
          "exact_score_gt_1": true,
          "linear_bits": 110,
          "gate": {
            "101": 1,
            "114": 1
          },
          "decoder": {
            "32": 32,
            "93": 9,
            "108": 108
          },
          "raw_num_bits": 3914,
          "raw_den_bits": 3802
        },
        "best_active_in_reduced_domains": {
          "score_log_display": 1.241353491010159,
          "raw_log_display": 77.48754335260446,
          "raw_bits_display": 111.79089452547102,
          "exact_score_gt_1": true,
          "linear_bits": 110,
          "gate": {
            "101": 1,
            "114": 1
          },
          "decoder": {
            "32": 32,
            "93": 9,
            "108": 108
          },
          "raw_num_bits": 3914,
          "raw_den_bits": 3802
        }
      }
    },
    "padded": {
      "prune": {
        "passes": 2,
        "tests": 518,
        "pruned": 464,
        "min_optimistic_slack_log_display": 0.25954257518090085
      },
      "prune_s": 0.015967562998412177,
      "domains": [
        64,
        48
      ],
      "gate_sizes": {
        "32": 4,
        "101": 4,
        "108": 2,
        "114": 4,
        "115": 4,
        "121": 3
      },
      "value_sizes": {
        "32": 2,
        "91": 2,
        "93": 4,
        "97": 2,
        "100": 2,
        "108": 2,
        "109": 2,
        "114": 2,
        "115": 2,
        "121": 2
      },
      "solve_s": 3.0505880959972274,
      "stats": {
        "gate_assignments": 1536,
        "visited": 1536,
        "decoder_factor_products": 33770,
        "residue_combinations": 64470,
        "z_active_variables": 6,
        "v_active_variables": 10
      },
      "solution": {
        "best_global_including_off": {
          "score_log_display": 0,
          "raw_log_display": 0,
          "raw_bits_display": 0,
          "exact_score_gt_1": false,
          "linear_bits": 0,
          "gate": {},
          "decoder": {},
          "raw_num_bits": 1,
          "raw_den_bits": 1
        },
        "best_active_in_reduced_domains": {
          "score_log_display": -0.14494087010962176,
          "raw_log_display": 77.48754335260446,
          "raw_bits_display": 111.79089452547102,
          "exact_score_gt_1": false,
          "linear_bits": 110,
          "gate": {
            "101": 1,
            "114": 1
          },
          "decoder": {
            "32": 32,
            "93": 9,
            "108": 108
          },
          "raw_num_bits": 3914,
          "raw_den_bits": 3802
        }
      }
    }
  }
}
