# Phase 117 — nested natural-source scaling, independently frozen evaluation

Scope: controlled fixed-dictionary/model-topology data scaling, not a claim of general language reasoning, model-class optimality, 70B parity or GPU token throughput. No corpus text or learned lexical checkpoint is redistributed. All outputs here are source and aggregate evidence.

## Source and full cost

Official TinyStories pinned revision f54c09fd23315a6f9c86f9dc80f725de7d8f9c64, complete-story prefix. Old 5,464,305 bytes / 6,533 docs is the verified exact nested prefix of expanded 10,928,419 bytes / 12,533 docs. Cap was twice old actual bytes. New source retrieval 7.931 s. Native fixed old context dictionary (11,295 contexts, 14,853 trie nodes) refit on complete-story FIT/calibration tail 10,680,807 / 247,612 B, no validation access; FNG/MKN/WB actual cap 108,344 B. 633 admitted calibration choices, 45 exact calibration aliases, zero unresolved, completed frozen order. Full 214.865 s including count, 204.104 s calibration, full refit and scoring. These are not independently optimized new dictionary models. Source FNG raw 1.50981646 bpb; paid 1.58882880; old frozen FNG on the same expanded source is better by about 8,671.7 paid bits. This is retained as a valid negative source result, not hidden.

DGR structure transfer to new FNG, then two conservative all-use Q proposals (beta 23/84; direct rate 2/67), each exact physical fee, actual full paired source replay. New transferred and refitted DGR both 107,956 B (=107,935 base +21 operation bytes); raw gains 525,704.982 and 603,211.330 bits, paid gains 525,536.982 and 603,043.330 over new FNG. Refit improves same-size transfer by 77,506.348 bits; not a joint/global raw optimum. Entire DGR fit 111.844 s including 17.489 s transfer, 40.728 s posterior, 33.099 s bins, 19.379 s final score and proposals. Full expanded FNG/MKN/WB shared prep + DGR fit 326.709 s; not pure one-model time. Old/new CP lengths near matched, all actual code bytes charged.

Conventional 49,800-parameter matched frozen topology byte Transformer (2 layers, width40, 5 heads, context512, fp16 CP99,724 B) trained from same initial seed, batch64, threads2, AdamW, one pass expanded source: 10,928,419 targets/436 steps, 676.905 s training/680.916 s all-in, peak808,892 KiB. Old twice-pass target exposure 10,928,610, 191 more; optimizer schedule differs, not identical compute or state. Old successful all-in 289.045+308.018 s, earlier failed run ≥66.878 s separately. No validation tuning. All root computation on CPU, no GPU rental.

## Prospective validation
Freeze SHA 422070f8c60f7e7fda21d009b3b6b3456692555d200ac3ddc104b8c4cb4faeb4. All 13 model bytes and runtime/source hashes committed to local immutable manifest before any fresh access. Entire earlier retrieved prefix 1,298,042 B skipped; first wholly later delimiter start 1,298,128, fresh complete docs 299 / 248,341 B, entire retrieved prefix now 1,553,750 B. Zero exact document duplicates against larger training source or within panel. Different from previous validation panels. Exact/direct enclosing NLL intervals for discrete models, numerical stable float64 logsumexp for actual decoded FP16 Transformer. Table rounded; see JSON for intervals.

| Model | Raw bits/byte | Entire portable CP bytes | Raw+CP bits/byte |
|---|---:|---:|---:|
| Old FNG2 | 1.49409 | 108344 | 4.98426 |
| Old DGR1 | 1.44430 | 108365 | 4.93515 |
| Old TRG1 | 1.44420 | 108377 | 4.93544 |
| Old MKN | 1.63446 | 104174 | 4.99030 |
| Old Witten–Bell | 1.54620 | 106171 | 4.96636 |
| Old Transformer1 | 3.08031 | 99724 | 6.29280 |
| Old Transformer2 | 2.53783 | 99724 | 5.75031 |
| New FNG2 | 1.49898 | 107935 | 4.97597 |
| New transferred DGR | 1.44962 | 107956 | 4.92729 |
| New refitted DGR | **1.44277** | 107956 | **4.92044** |
| New MKN | 1.63739 | 105986 | 5.05160 |
| New Witten–Bell | 1.54514 | 105572 | 4.94601 |
| New Transformer1 | 2.60993 | 99724 | 5.82242 |

New DGR best raw and whole-model paid, but modest raw improvement over old DGR; new FNG raw actually worsens, and new one-pass Transformer does not match old two-pass score. No tuning on this panel. Comparisons are scoped to actual small byte predictors, not semantic downstream capability. All CPs actual sizes, common overall upper bound 108,377 B; FNG fixed cap 108,344 B, old DGR/TRG slightly exceed latter. Source scaling/selection and full exposure costs differ. Score times from shared cache are not per-model independent deployment throughput.

Failure provenance: initial prospective evaluator scored first three arms then TypeError formatting MKN's tuple interval. Frozen original evaluator retained unchanged; exactly two `isinstance(nll,(list,tuple))` corrections in separate fix, no model/law/data/filter change, all fixed arms replayed on same already-retrieved panel. Initial log creation-to-last-write ~9 s, repaired ~27 s (filesystem seconds, not exact process timing); retrieval 6.821 s; repaired sum of per-arm score intervals 24.565 s. Not independent second test. Independent critic verified source/fixed fit, paired DGR refit, frozen model hashes, mechanical repair, neural control. 
