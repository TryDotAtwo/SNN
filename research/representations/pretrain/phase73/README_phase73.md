# Phase 73: source-selected causal dispatch on an unannotated mixed byte tape

## Question and scope

Can independently learned portable numeric and relational executable modules be composed in one causal raw stream without given record positions or routing labels? This is a transfer experiment, **not** a from-scratch language model. The module family, arities, and output encoding are inherited. Marker bytes, capture mode, applicability and offered shared route are chosen from source raw evidence. The same raw literal/COPY reserve is retained everywhere. The oracle offsets only enter diagnostic evaluation after source freeze. Unknown semantic framing is not assumed uniquely identifiable.

## Source evidence (frozen before the fresh test)

1,740,851 observed bytes, four byte-balanced strata (arithmetic, composed expressions, natural relation text, independent public-domain prose) were interleaved preserving within-domain order. No extra identifying marks or state resets. Shared baseline PPM depth 5 plus COPY length 38, 18-byte code.

The byte-marker discovery retained 8 candidates. The arbitrary-length marker suffix-automaton scan enumerated all 2,633,246 noninitial end-position classes (1,514,385 safely excluded by first-byte support); a resource-bounded downstream scan explored 45 classes and retained 55 offers. The unsearched classes remain unresolved. Their directed anchor scores and a gate-independent bound rule out all 55 *offered* index alternatives replacing the respective byte incumbents, not global marker optimality. A separate safe output-prefix bound reduces potential starts on this source from 682,053 first-byte candidates to 140,457; it does not invent output words or hidden record IDs.

All 32 offered single-module byte-rule/gate candidates were scored by exact positive outward renewal replay. The full actual selected joint FRD1 (1,024 B) has paid gain 597,415.39554574 bits versus the identical 18-byte baseline, including incremental code 1,006 B. All sixteen offered subsets/gates plus two actual one-hot offers were compared; the final uniform joint rule beats the separately coded 1,002 B explicit known-role frame control (586,797.00721662 paid bits) by 10,618.38832912 bits. No globally optimal routing or grammar claim. Selection uses the actual finite offered code and interval scoring, not observed-label accuracy. The source diagnostic, performed only after freeze, showed all 26,016 true answer onsets active with positive correct native support, 49,462 total active positions, of which 23,446 false onsets. Native mean gold mass 0.81619; strict unique mode 18,619/26,016, ties-inclusive upper 24,640/26,016. These are conditional native heads, **not** the full model's raw answer-generation accuracy. False onsets are charged through continuous raw likelihood.

The new test protocol and freeze precede any fresh data. See `prereg_mixed_frame_phase73_test.md` and `mixed_frame_phase73_frozen.json`. The public packet contains aggregate metadata, exact source score tables and executable code, not the oracle, source/test raw tape, record IDs, or third-party source corpus.

## Independent frozen test (completed)

The new tape was 339,119 bytes (2000 simple numeric, 1542 composition, 718 official built-in-template natural relation records, and 84,790 bytes of different public-domain prose). All structured prompts are generated independently of prior prompt IDs. Source CP unchanged. Full code-paid likelihood improvement vs the baseline:

| Frozen model | Actual code | Paid gain (bits) |
|---|---:|---:|
| joint learned frame and uniform routing | 1024 B | +119,928.497584 |
| explicit frame role | 1002 B | +106,583.572533 |
| arithmetic only | 236 B | +91,782.534987 |
| composition only | 333 B | +33,323.125731 |
| natural only | 509 B | -2,392.097776 |

The joint learned frame exceeds the explicit role control by 13,344.925051 paid bits and the best single module by 28,145.962597. Its raw gain excluding incremental code is 127,976.497584 bits (0.37738 bit/byte on the entire continuous tape). Full native conditional gold mass 0.75127, requested 4260, active 4259, positive correct native 4214, strict mode 2771, ties-inclusive upper 3694, false activation 3542. In arithmetic-only control exact native conditional output on all 2000; composition-only 1541/1542. Joint routing introduces ambiguity, so these are not joint full-model generation scores.

Important negative: the independent official natural language template distribution is substantially different from the original annotated corpus. On those 718 examples the native mean gold mass was 0.09387, strict mode 46/718, ties-inclusive upper 153/718. The natural-only code earns only 1535.902224 bits before its 491-byte incremental fee and loses after fee. This does not establish robust natural-language transfer, learned expressivity beyond module family, generic pretrained transformer replacement, GPU speed or 70B quality. Score is a whole-tape proper likelihood, not a percentage of correct generated words. Exact directed intervals and unrounded diagnostics are in the aggregate test JSON. The fresh generation and evaluation process took 77.503 s on CPU, not inference benchmark throughput.
