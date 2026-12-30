# Exact joint segment updates through mandatory cuts and a certified row relaxation

## Scope and decision
The actual observed gate/decoder factor graph in the trainer (see separate exact padded-cost certificate) has exogenous per-row probabilities and no effect of the readout on future state. A whole-segment mixture is different: the observed likelihood is a SUM over latent boundaries, and max over tied gate/operation choices cannot be interchanged with that sum. We seek exact joint finite updates only after marginalizing paths correctly, with inexpensive structural bounds/fallback when full solving too costly. This extends root's prefix-closed segment law to local operation choice and jointly tied gate rows. It does not replace architecture's existing fixed-source singleton sparse sweep. Primary prior bucket elimination / induced interaction width: Dechter, Artificial Intelligence 1999, https://doi.org/10.1016/S0004370299000594 ; mini-bucket B&B Kask and Dechter, IJCAI1999, https://ijcai.org/proceedings/1999/62 ; segmental language models Kawakami et al. https://aclanthology.org/P19-1645/ . No claim prior general MAP algorithms new.

Assume each source alternative at start s is a deterministic causal function of raw prefix/program, independent of prior latent segmentation and selected readout assignments except the local operation selection already represented. Each row has operation variable O_s; choosing o selects a retrieved nonempty source string r_s(o) or absence, and a gate variable G_s(o) (can differ by operation) or fixed off. Gate domains exact finite values in [0,1), one-byte background q_s>0 frozen at actual observed byte. On absent/off source BG weight q_s. On present source, choose whole copy with mass g, one-byte BG with mass (1−g)q_s. All source traces and support compilation priced. If editing operation changes future raw memory/source trace beyond this declared local selection, the row factors are invalid; compile its true new trace or use general causal replay/latent-state sum. No hidden forced boundary/EOS.

## Exact fixed-horizon DAG and dynamic prefix
For actual observed raw x of length T, LCP at start s between source and x[s:] gives m. A full compatible source length n reaches boundary d=s+n≤T; if m=T−s<n, its unfinished copy contributes terminal acceptance at d=T; if mismatch before T, no accepted copy edge (but BG loses the gate mass!). Each compatible full or terminal-partial edge has weight g; BG edge always to s+1. Sum of all path weights 0→T is exact raw prefix likelihood, not probability of forced ending boundary. Prefix path partition: final segment starting before T unique; full ending exactly T counted once; unfinished matching copy accepted even if later unobserved continuation.

For every prefix t≤T, maintain unnormalized boundary mass F_t and active pending masses. Each source start s with actual F_s g contributes pending mass to every compatible cut s<t≤s+min(m,n−1,T−s). If complete compatible, add same mass to F_{s+n}; pending stops strictly before completion. If later mismatch, pending mass still valid at earlier compatible cuts and expires on first incompatible next byte. Then L_t=F_t+sum active pending, L_0=1, conditional observed next-byte probability L_{t+1}/L_t. Exact rational implementation schedules future boundaries and signed start/expiry events in dictionaries, discarding after process; output O(T) vector only because consumer requested it. Signed pending cancellation exact in Fraction; finite interval backend should use positive active sum tree or outward-safe subtraction, not silently clamp negative approximate masses. Live future event count recorded, LCP/source storage and exact bit growth charged. The all-prefix law correctness was verified by independent recursive segment-draw sum for each cut.

For final likelihood relative to frozen BG, rescale boundary masses by product of q's along raw prefix. One-byte BG multiplier is 1 or (1−g); compatible copy s→d has relative multiplier g·b_s,d, b=1/∏_{i=s}^{d−1}q_i. Positive factors, no subtraction. Compile copy boosts per exact (s,d) only, reuse equal source outcome by true content equality. Direct range products used, cost sum queried lengths; prefix product/other exact data structures are alternatives with actual bit costs, not assumed universally cheaper. Strong direct comparator compresses all inactive starts, maps copy exit to next active event using lower-bound search, then backward DP; already known architecture method, not novelty claim.

## Mandatory cuts and factor graph
Union all final-compatible possible-copy arcs s→d over operation/gate domains (positive possible gate). Cut c between bytes is mandatory if no such arc crosses strictly s<c<d. Every accepted DAG path visits c, hence raw-prefix likelihood factorizes into product of local path sums of consecutive mandatory blocks, internal block stop at actual boundary; final block includes prefix acceptance. Sufficiency survives overapproximation, no assumption every union edge jointly reachable. For cuts safe at EVERY intermediate horizon, use union of compatible pending intervals instead; later-failing copies can still cross earlier cuts. Final-horizon cuts alone cannot serve all earlier-prefix factorizations.

Within each mandatory block, scope comprises all nonfixed tied variables influencing its row weights or endpoints. Row off if all allowed g=0 or source absent; operation alternatives with identical effective (selected gate reference, presence, accepted exit, relative boost) for every row are score-equivalent on this horizon; remove those local dependencies. This is exact pointwise data objective, no future target leakage in source/gate features. Copy compatibility uses observed suffix only to calculate likelihood, not as prediction input. Blocks with identical relative program signature (including typed variable IDs, domains/effective row outcome and boosts, local exit offsets) have identical factor functions; count multiplicity and exponentiate each table entry. Mismatch-only singleton row has bg multiplier1−g independent of q, enabling many exact grouped signatures. For each scope assignment compute full local SUM-product (latent boundary marginalized), then MAX-product across the resulting variable-factor hypergraph; repeated variable occurrences across blocks create edges and may couple gates bypassed by compatible copies. Not the simplistic original bipartite factor graph unless actual scope structure supports it.

Variable elimination after path sums: choose bucket by current actual domain-cardinality product ×number factors (structural arithmetic proxy). Exact positive factors multiply; unary code costs if additive can be included. Fixed global lex tie via semiring pairs (positive score, negative mixed-radix lex index accumulated once per variable); products combine score multiply and tie add, max lex valid because weights positive. Save argmax per remaining scope, reconstruct reverse order. Explicit entry/work caps refuse infeasible table path; no partial exact answer. Live factor/backpointer record cap includes retained input tables, working copies and anticipated new result+arg entries; not physical bytes, actual Fraction bit sizes, signature dictionaries, planning scans/loop overhead separately charged. Worst-case factor scopes/interaction width may remain huge, no universal tractability. Integer padded code cost can require separate residue factor/global constraint; do not silently replace with additive proxy (separate actual joint padded proof).

## Certified fallback without dense factor tables
Given restricted partial domains, backward relative U_T=1. At each start pick maximum over allowed operation alternatives and its selected gate domain:
 U_s = max_{o,g}[(1−g)U_{s+1}+g·b_s,d U_d]
for present source (copy term zero if failed), absent source U_{s+1}. Gate extrema suffice for each o because expression affine in g with nonnegative successors; local operation and its selected gate chosen consistently within row (typed variables distinct). Relaxation permits shared tied variables to differ across starts/documents, so upper on all actual completions by backward induction. If all domains singleton, exact. For reset corpus multiply per-document upper and optional independent positive unary max weights (may loosen). Full exact feasible assignment gives lower. B&B chooses unresolved variable by actual conflicting row argmax values/occurrence counts, heuristic only; exact prune below incumbent, equality only respecting lex branch minimum. If resource cap stops, inherited parent upper remains valid for unexplored subdomains; return finite score interval and distinguish certified value from identity. Root bound setup charged even if expansion cap zero; no guessed priors. No max-sum swap disguised as exact infer.

## Actual structural evidence and test
On the two architecture frozen CLUTRR source heads, 335 train docs/65,436 bytes (same approved data, do not include raw payload), independent structure probe with all candidate start slots: 24,085 nonempty source slots, 23,236 failed before final horizon, 849 complete compatible edges, max source length14, no terminal partial in this particular corpus, max compatible pending union4. Final mandatory blocks 64,748, of which64,419 singleton, max block10; all-intermediate-horizon-safe blocks63,912, of which62,999 singleton. Previous-byte gate scope max8 on final blocks, but this alone says nothing about global tied factor width. Retrieve .404s/compile .192s diagnostic. Strong evidence local block structure can be sparse, not claim all real inputs.

Actual evaluator check uses existing two learned gate readout heads only, each has one occupied gate cell: first capture-start event key, second previous-byte101; source configurations/readout key functions as supplied architecture. One global operation choice OFF/head1/head2, each existing active cell full existing D=4 grid; other cells inactive. 48 joint assignments but only 7 distinct effective models (unused other head rate irrelevant). No new source/feature fitting; correct strong direct comparator evaluates only distinct effective models with pre-indexed active events. Exact background independently reconstructed BOS-aware order2 Witten–Bell/KT; retrieve via actual source code. All48 factorized scores equal cached exact direct scores. First head g1/4 gain121.47577231079958 nats; second g1/4 552.7657281703796, matching architecture display. Exact best joint choice second source, g1/4; inactive other gate off by tie. Under incremental actual gate-wire-only cost (shared preinstalled source assumed) second net508.40430861454297 nats; switching-source selection/ABI/deployment cost must be charged separately, not free or broad compression claim. Other source rates exact in recorded result.

Restricted actual compile: 2,500 potential active source events, 3,524 LCP byte comparisons, 1,250 boost product factors. 64,842 mandatory blocks→152 exact unique signatures→4 aggregated scopes/73 table entries; 11,989 signature row evaluations; elimination64 bucket assignments/188 factor multiplies, peak181 factor/backpointer records incl retained input, max bucket scope3. Max exact table entry component26,848 bits (bit costs real). Prep exact bg .684s, retrieve .634s, compile1.363s; strongest direct compressed event recursions7,500 and .159s scoring; factor build .588s + elimination .027s, SLOWER for these 7 distinct models. Do not force factor tables on actual tiny edit set. Structural reuse route intended for many jointly interacting tied variables when full cost ledger shows benefit; direct exact compressed replay remains. No GPU/quality/70B claim.

Independent controls 42 causal small graphs with operation-dependent gate rows, 1,008 full assignment exact score checks against independent recursive law and factorization, 6,048 every-prefix comparisons, 1,050 row upper/singleton checks, exact elimination and branch-bound optimum identity. These validate implementation not a model benchmark. Source segment_joint_certified.py. Actual regression accepts existing heads and source/unpack/key functions, no raw dataset published. Parent coordinates Git. Critic preliminary PASS on union cuts/prefix and row relaxation; full code audit requested.

Recorded actual restricted comparison:

{
  "controls": {
    "graphs": 42,
    "exact_factor_assignments": 1008,
    "prefix_probability_checks": 6048,
    "row_relax_checks": 1050
  },
  "actual": {
    "raw_bytes": 65436,
    "docs": 335,
    "source_heads": 2,
    "full_joint_assignments": 48,
    "distinct_effective_models": 7,
    "exact_gain_by_source_rate": {
      "0:0": 0,
      "1:0": 0,
      "1:1/4": 121.47577231079958,
      "1:1/2": -268.3652233723478,
      "1:3/4": -1010.2076129987145,
      "2:0": 0,
      "2:1/4": 552.7657281703796,
      "2:1/2": 451.63770190904324,
      "2:3/4": 77.77393765242596
    },
    "raw_best": {
      "gain": 552.7657281703796,
      "assignment": {
        "('g', 1)": "1/4",
        "('o', 'frozen-head')": "2",
        "('g', 0)": "0"
      }
    },
    "incremental_gate_wire_only_best": {
      "net": 508.40430861454297,
      "assignment": {
        "('g', 1)": "1/4",
        "('o', 'frozen-head')": "2",
        "('g', 0)": "0"
      }
    },
    "direct_active_events": 2500,
    "direct_event_recursions": 7500,
    "bg_s": 0.6839277830003994,
    "retrieve_s": 0.6336804401362315,
    "compile_s": 1.3628048850077903,
    "exact_direct_comparator_s": 0.15936767800303642,
    "factor_table_s": 0.5879309340089094,
    "elimination_s": 0.027432382994447835,
    "compilers": {
      "lcp_byte_comparisons": 3524,
      "unique_source_outcomes": 2500,
      "source_option_occurrences": 2500,
      "compiled_rows": 65436,
      "boost_factor_products": 1250
    },
    "factor": {
      "blocks": 64842,
      "unique_signatures": 152,
      "scope_hist": {
        "0": 62385,
        "2": 2415,
        "3": 42
      },
      "aggregate_scopes": 4,
      "table_entries_required": 73,
      "signature_row_evaluations": 11989,
      "max_exact_entry_bits": 26848
    },
    "elimination": {
      "bucket_assignment_evals": 64,
      "factor_multiplies": 188,
      "backpointer_entries": 17,
      "peak_live_entries": 181,
      "max_bucket_scope": 3,
      "plan_bucket_calls": 9,
      "retained_input_entries": 73
    }
  }
}
