# Phase 60 — actual causal raw copy transfer and context-dependent discrete memory

## Two materially different independent validations

### 1. Causal raw sequence, public-domain prose, no question/answer boundaries
Prospective new source Project Gutenberg #1727, Homer, *The Odyssey*,
translated by Samuel Butler (1835–1902), public domain in the USA:
https://www.gutenberg.org/ebooks/1727 .
The official UTF-8 artifact and exact raw body split are recorded in
`pg1727_causal_copy_manifest.json`. Retain bytes between START/END
markers; 698014 bytes, 435294 FIT prefix, fixed 262720-byte suffix.
Same book contiguous, unseen by learner rather than iid independent.
Both arms start separate BOS on each panel. No raw corpus distributed.

Base CTQ1, full raw bit-context fit with actual paid discrete tree rows,
18653 bytes, FIT NLL1057708.115–1057708.362, full preparation/training
81.240899s, peak673468KiB. The new CIC1 process at a renewal boundary
chooses either a literal from the same frozen causal base (a/T) or a
nonempty interval from the already emitted prefix of length≤K (b/T),
uniform over actual intervals. Empty prefix uses base. Every latent
segmentation shares the observed causal prefix, and a copied phrase may
remain pending at the observed horizon. The observed prefix likelihood
sums both complete and censored branches, not an incorrectly forced
return to a renewal boundary. There is no supplied field boundary or
tokenizer, and no STOP assumption for this infinite process.

For complete-match count C_i(l) from intervals ending by i,
D_i=sum_{l=1..min(K,i)} (i-l+1), ratio to identical base prefix:
`R[i+1]+=R[i]a/T`,
`R[i+l]+=R[i]b/T*C_i(l)/D_i * inv_base(i:i+l)`.
Censor includes every source start matching the observed suffix and
every admissible full interval extending that suffix. Offline count index
is only an exact acceleration of likelihood on the observed raw trace;
it never grants future input to any generative source choice.
Positive binary scaled lower/upper mantissas implement U128 exact
outward rounding of add, mul and div. Native score endpoints are exact
integers (m,e). Directed log bounds use those factors, not FP score
acceptance. 30 constructed Fraction reference controls include pending
branches, repeated and short inputs. Causal online inference still needs
a growing source index or source bytes; the native *offline* score is not
a GPU or autoregressive sampling speed result.

Actual FIT indexed lengths1..52, named counter payload90,541,152 bytes.
100 actual complete dyadic gate/length candidates. Selected K16, a7/b1,
18663-byte portable CIC1 (+10B); paid gain107948.947066308–107948.947066309
bits, lower exceeds every rival upper by189.81886bits; total native
47.803s plus actual base81.240899s =129.043899s (soft cap129.031 slightly
exceeded). Unvisited length/gate menu unresolved, no global optimum.
Hard process address space cap derived from half available memory;
named index not whole physical RSS. Code changes after FIT only add
frozen evaluation entry and generic input safeguards; exact score unchanged.

Single frozen suffix (262720 B), both CP and listed evaluator sources
hashed before suffix access, no post-validation tuning:
- CTQ raw NLL715806.741158–715806.889226 bits.
- CIC raw NLL598312.290696–598312.438763 bits.
- Exact raw gain117494.450462535–117494.450462536 bits (16.41427%);
  actual 80-bit checkpoint fee ⇒ **paid117414.450462535–117414.450462536**.
- Base teacher-forced compile/replay/score5.37663s; native extra source
  index/base2.41482s and score .28756s; full evaluator8.21784s. No
  online generation, quality or throughput claim.

This is a real natural-language causal prefix NLL transfer of a learned
discrete operation, against the same static CTQ. It does not compare
against strong adaptive PPM/CTW/LZ methods or large trained Transformers.
Prior art: Allison, Edgoose & Dix, *Compression of Strings with
Approximate Repeats*, ISMB 1998 pp8–16,
https://www.cantab.net/users/mmlist/ll/Publications/1998ISMB/ ;
latent repeat marginalization, EM and code price are known, not our
novelty. Their complete base-state return is different from this
externally censored prefix and specific bounded source-interval law.
Ziv–Lempel 1977 DOI10.1109/TIT.1977.1055714. Contribution here is scoped
proper discrete operation integration, exact directed scoring and actual
heldout result, not invention of source copying.

Reproduction: official source SHA and split in manifest. Build
`g++ -std=c++17 -O3 causal_interval_copy.cpp -o causal_interval_copy`.
Fit baseline via previous phase57 CTQ files (`ctw_quant_fit_driver.py`,
CTQ codec/compiler and score; use PYTHONPATH to prior phase sources if
not copied). Native FIT consumes generated CTE1 event ledger, not supplied
semantic features. `pg1727_copy_fit_native.jsonl` is aggregate per
candidate/length only; no raw per-byte ledgers. Frozen evaluator validates
exact CTQ/CIC embedding and source digest; consumes one fixed gate only.
Portable binary checkpoints included. No paid GPU.

### 2. Context-dependent source-query copy (synthetic generated PrOntoQA)
Original TRAIN only, already authorized 1000 source/query frames,
31723 query bytes; no labels. QCG1 makes COPY gate a shared learned
function of the causal QCT context row ID. Gate dictionary is canonical
minimum actual global/parent-inherited/dense map. OFF and global QCC
remain proper fallbacks. FP expected counts and leave-one-gate affine
sensitivities propose shared operations; exact full changed-frame chart
score plus physical whole checkpoint accepts strict gain. All hidden
segmentations included. 172 causal row IDs (150 observed in FIT), 159
OFF/5 near-COPY(1,127)/8(5,11), parent inherited map21 bytes vs31/44.
Original QCC1116B → QCG1142B, +26B. TRAIN NLL31116.721–31116.798 →
26715.765–26716.737, exact paid gain4192.060638–4192.956177 bits;
12 accepted strict edits/46 actual candidate replays, no ambiguity,
finite proposed neighborhood exhausted; actual37.48557s, RSS100752KiB.
Not global optimum.

New source-only validation prospective seed domain
RAW_QUERY_GATE_VALIDATION, official pinned v1 generator, hops5/6,
500 each. Maximal deterministic full-frame prefix under435294 raw
source+query bytes: 993 rows (497+496),435185 bytes, next450-byte frame
inadmissible. 31505 query bytes. No answer extraction, no prior source
validation reuse, no semantic TEST. Frozen exact CP, evaluator/core/helper
SHA match and same baseline/proper STOP laws:
- QCT 41442.688–41442.763 bits approximately.
- QCC 31759.556–31759.633.
- QCG 27672.648–27672.724.
- Raw extra gain4086.870804–4086.947357 bits, fee208 bits ⇒
  **paid3878.870804–3878.947357 bits**; 12.868% extra reduction over QCC,
  33.227% raw reduction relative to QCT across the same rows.
- All 993 individual raw query likelihoods strictly better; 0 ties/0 worse.
  Total6.986s, RSS30812KiB. No claim logical reasoning or future all-input
  individual dominance. No further tuning on this panel.
The actual trained QCG CP is provided alongside original QCC/CTQ
checkpoints in phase59; source and validation prereg are included.

## Negative and theoretical progress toward raw semantics
JQC1 uses learned class-conditional lowbit QCC gate deviations in a
proper joint raw prior P(y)P(q|x,y), with OFF1 geometric reserve and exact
posterior normalization. Original TRAIN only: 30 actual exact offered
class gate changes, none paid, CP1144B unchanged, joint delta0, conditional
answer NLL998.828–998.889 and known-class MAP530/1000 unchanged.
Finite FP-proposed menu negative, not all possible conditional laws.
No new answer TEST. This confirms source copying itself is not evidence
of learned logical relations.

The first/last-copy and uniform endpoint scalar hit architectures were
excluded (phase59). New general nested marks allow two latent source
references inside a single copied phrase, proper no-mark/partial fallback,
joint endpoint factorization without independent marginals, shared
Green/SCC contraction without materializing all raw span pairs; exact
parent interval posterior credits. Source-only controls and independent
proof/source audit passed, no natural fit. Since marks are selected
after emitting a segment, marginal query law is invariant to their
weights: cannot learn marks from raw query NLL alone. Need jointly
generative typed roles with observable raw effect and semantic likelihood,
or proper independently priced paired evidence. See attached nested
mark proof/source and general activation envelope. Passive all-bracket
marginal identifies a proper bilinear operation iff its exact compatible
stochastic polytope is singleton; positive full reachable-rank counterexample
shows why end-label observations need not identify internal semantics.
No claim proof of reasoning capacity or superiority over 70B.
