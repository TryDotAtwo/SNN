# Exact shared categorical-law dictionary and compositional proposal execution

Scope: source-only constructed CPU controls; no GraphLog body, old natural
test, or model retraining. Actual BCD1/BCS1 portable semantics and full code
price preserved. Prior verified exact descriptor/int evaluator remains
the general comparison and fallback; this v2 changes physical execution,
not fitted operation law. Training agent owns BCD structural selection;
root owns actual data and comparisons.

## Exact law dictionary and low-bit arithmetic

Fixed common kernel Q=dG (positive base integer counts B, d=sum B,
G=2^k) from shared chart. Any BCD-compatible positive row has integer
K_y=Q q_y. Equality of the entire integer row vector is authoritative;
intern identical actual laws, not coincident hash. Decode actual
portable wire first. Keep pair-to-law membership and one physical
payload per distinct law, including shared refs or identical inline
laws. Base-identical row has no runtime correction but any actual
code bytes still charged. Generic adapter computes each distinct
categorical law packet once; dense/sparse payload offsets shared.

Exact base-plus-spike decomposition: find y0 attaining min K_y/B_y
by cross products (u128 for u64 factors). If that ratio is integer
u with 0<u<G, each residual K_y−u B_y divisible by d, then
v_y=(K_y−uB_y)/d nonnegative integer, Σ v=G−u. At least one v_y=0
because of min. This is exactly a proper base reserve u/G plus
added atom tickets v_y/G. Single spike stored in row descriptor;
multi-spike payload stores nonzero (label,ticket) words only when
no greater physical payload than dense (2s≤C), else dense exact.
Recognition is from decoded law, no approximation or target feature.
Positive runtime reserve and total verified.

At a product node v define aligned H_v,ab as in prior exact chart.
For a shared law group g, aggregate H_g=Σ_(a,b in g)H_ab.
Use one correction per group:
- default scalar mass starts S_v/d;
- for sparse law of total g_ticket subtract H_g*g_ticket, add
  d*v_y*H_g at each nonzero atom;
- for dense law subtract H_g*G and add K_y H_g;
- expand remaining common base once.
Actual integer partial mass is nonnegative and exact, and the prior
node-local u64/u128/GMP width proof still holds. Dense output expansion
scales with distinct law groups rather than pair references.
An actual candidate edit changing many shared pairs is grouped by
exact OLD and NEW law vector pair. If child values unchanged, only
H_group for these changed memberships needed; subtract H_group K_old
and add H_group K_new. Each intermediate kernel after group replacement
is a proper hybrid. Dirty children still use full shared contraction,
exact equality clears downstream dirty. All actual uses handled, no
one-use approximation or distribution change.

## Exact disjoint pair rectangles

For each law group's arbitrary pair set, build its left-neighbor map.
Group left labels with identical right-neighbor set. Each group
defines rectangle A×B (all pair memberships present), rectangles
disjoint and exactly cover original pair set. Also build transpose
(right-neighbor classes); no minimum arbitrary biclique claim.
Per split contraction on a rectangle equals
(Σ_{a∈A} x_a)(Σ_{b∈B} y_b). If edge count E and R rectangles,
products fall E→R; total adds within rectangle sums plus sum over
rectangles ≤E−1 because a+b−2≤ab−1. Logical packed payload:
explicit pair=8B, rectangle descriptor=16B plus 4B per left/right
label; choose rectangle plan only if no worse product count,
addition count and actual named payload (at least one strict
improvement), otherwise direct. Both orientations considered,
conservative Pareto selector; compile cost measured, not inferring
latency from arithmetic counts. All group weights/Q alignments exact.
Group model planning and row packet preparation separate from chart
pool cap; allocator overhead and process RSS not hard bounded by a
named payload figure. Sparse/dense general fallback remains.

## Shared normalized inside/outside proposal

Existing exact retained integer chart gives q_v=Z_v/S_v for every
shared node, no separate repeated per-word forward pass. FP convert
to normalized distributions; exact scaled ratios use leading GMP
mantissa/exponent only in the proposal path. Structural weights at a
product node: ω_ab=m_ab W_a W_b/W_v; linear sum analogous mW_a/W_v.
All normalized weights are exact in the real algebra and independently
rounded FP for the proposal. No target-generated structure in this
forward chart. At each counted root add λ_v[y]=c_y/q_v[y].
Reverse topological adjoints accumulate all parent terms and both
arguments even when the same child is referenced twice.

For product node and each actual proper pair law K, define
ell_v(a,b)=Σ_y λ_v[y] K_ab(y). Common base projection ell0 once.
Sparse law projection = reserve*ell0 + Σ atom ticket*λ_y; dense
projection dot once per distinct law. Child adjoint for split ω
is ω Σ_b q_right[b] ell_v(a,b), similarly right. It can be
calculated from positive default residual mass after subtracting
active memberships, plus projected positive corrections. Rectangle
groups sum opposite child probabilities once per rectangle then
update each included label. True residual nonnegative; any tiny
FP negative from rounding is clamped only in the proposal, counted,
never used to certify score or exact law.

For proposed expected counts at EVERY pair (including absent rows),
form H_v[a,b]=Σ_split ω q_a q_b, one flattened row per product node.
Gradient tensor before multiplying by actual K equals sum_v
H_v(flat) outer λ_v. Batch this as H^T Λ via dense FP GEMM, then
elementwise multiply by K. This is standard chain rule / inside-
outside on the SAME shared DAG, exact algebra (Goodman 1999
https://aclanthology.org/J99-4004/; Eisner 2016
https://www.cs.jhu.edu/~jason/papers/eisner.spnlp16.pdf), not claim
new probabilistic EM theorem. Sharing removes redundant subwords
and per-split C³ outer accumulation. Current implementation exact
integer chart + native FP reverse/outer, NumPy GEMM proposal only.
Use chunks sized from additional actual memory cap. Native q+adj
O(JC), normalized term weights O(E), row projection scratch, Python
K/G/GEMM-output O(C³), chunk H/L O(B(C²+C)). Exact incumbent chart,
descriptor, constructor temporary, GMP/BLAS runtime and allocators
separate. Failed deadline/cap/nonfinite/zero-target proposal returns
explicit unresolved, never partial count. Existing strict whole-code
integer scorer remains sole acceptance authority.

## Measured combined constructed control (root ran once)

Actual portable BCD1 model and two offered shared-entry edits, all
884 B. C20,193 constructed descriptors (same source-only fixture
shape as previous exact chart, NOT natural data), 769 targets,
2,395 shared nodes and 9,331 terms. 271 active pair references,
4 physical distinct laws (102 dense pair rows shared into 2 dense
payloads320B; 100 multi-spike pairs into one payload32B/support2;
69 single-spike pairs). 3 rectangle groups, 5 rectangles,
remaining 2 direct pairs. Named pair plan368B; effective products
per split271→7, adds61. Each 100-pair shared edit became exactly
one grouped delta with one rectangle, pairplan96B. Rule packet
40,992→9,024B (old expanded vs actual shared packet).
No actual code/model quality difference.

Old exact native and new grouped exact native matched every
descriptor full distribution, exact MAP and directed paid
score intervals. Old prep.032505s, new.029087s.
Old runs .134309/.146194/.132352s; new .018095/.023675/.019639.
Old named contraction attempts 2,418,675 / 2,293,161 / 2,312,484;
new 62,475 / 58,071 / 58,749. Group compile time within new runs
.0613/.1567/.1903ms, packet/wire decode also charged in run.
Same complete useful consumer (prep + baseline + 2 edited
runs + certified counted score/MAP): old .445964s,
new .091023s (~4.90× constructed CPU, same exact law/code).
Full vector exports for parity separate, not ordinary required
consumer. Both did no score sign ambiguity in this constructed
dictionary example. Total controls1.56070s, aggregate peak
47,588KiB. A source-control baseline state switch exercised
commit after matching, not trained acceptance/quality.

Shared FP IO: exact simple analytic dyadic count control PASS,
plus dictionary fixture above. 2,182 product nodes, 8,925
weighted split terms, 193 sum nodes; 7 chunks of capacity313
under2MiB named additional cap (2,095,256B named incl native
prep/arrays). Native preparation .003635s, reverse .014992s,
GEMM .003204s, total .023135s. Root dense per-word reference
20,859 inside splits, .913488s; incremental same expected-count
consumer ~39.5× constructed, or cold exact plan+initial chart+
proposal .0703s vs .9135 (~13×) if no incumbent prepared.
Exact structural occurrence total3815, FP output sum3815
(dense reference 3814.999999999999), max absolute tensor
difference 1.137e−13, L1 diff8.25e−12, zero round clamps.
These are numerical diagnostics, NOT certified FP expected
probabilities or proof of improved heldout learning. No GPU.
Final source reviewer PASS; transactional stale-alt guard
added after review (C clears availability before candidate
packet parse, wrapper export/map require available model wire);
no valid-control behavior change, no repeated full control.

Actual source-only aggregate native_grouped_dictionary_check.json
in shared authorized scratch, parent owns staged build.
Native expected-count/strict-score session ABI:
native_grouped_dictionary_io.Execution(lib,D,M,common_k=...,
memory=...,table_memory=...,adapter=LawAdapter(...)).
run(M,candidate=False) once; expected_counts(memory=...,deadline=...)
proposal; trial(X,deadline) strict native score+commit only sign>0;
False proves nonimproving offered model, None unresolved
needs resource replan/exact general reference. BCD adapter pairs
iterator must include all nondefault pairs (inline∪refs).
No corpus/test reference data opened by this implementation.

