# Uniform recurrent low-bit posterior precision from positive filter contraction
2026-12-31. Extends the independent approximate-reset certificate into an actual fixed-ticket recurrent state. No data, no fit, no GPU. Classical positive projective contraction (Birkhoff 1957, DOI 10.2307/1992971) and largest-remainder quantization are not claimed new. The result combines their exact rational one-sided likelihood guarantee, explicit minimal bit choice within this certificate, and physical no-exact-shadow state.

## Uniform projective-state error recurrence

Consider finite proper raw joint kernels M_x. Suppose every individual symbol transfer is strictly positive, or more generally every nonzero product of b consecutive raw kernels is strictly positive. Use one such positive block transfer A. Define exact global constants over the verified positive block set:

    ε = min_(A,j) [min_i A[i,j] / max_i A[i,j]] >0,
    β = min_(A,i,j) A[i,j]/Σ_k A[i,k] >0.

The second constant is an exact uniform lower bound on every filtered coordinate: the normalized output of a nonnegative input row times A is a convex combination of normalized rows of A (weights proportional to input probability times row mass). No fabricated minimum posterior floor. Both constants invariant to positive scalar rescaling of each block transfer, not arbitrary latent basis changes.

For exact and approximate positive posterior rows p,q, let U=max_j p_j/q_j, l=min_j p_j/q_j, and relative spread θ=U/l−1. This is invariant under independent common row normalization scales. Earlier elementary contraction: ratios after multiplying A are weighted averages of prior ratios; each column average shares a common mixture of mass ε of the reference q. Thus the spread shrinks by ≤1−ε and the min cannot decrease, so θ_after_filter≤(1−ε)θ_before.

Round the approximate normalized filtered row r to integer tickets t_j summing D by largest remainder: floor each D r_j, give remaining tickets to largest fractional parts, deterministic ties. Every coordinate incurs absolute error ≤1/D. Since r_j≥β, let δ=1/(Dβ)<1. Then

    (1−δ) r_j ≤ t_j/D ≤ (1+δ) r_j
    a=(1+δ)/(1−δ).

When comparing exact filtered p' with rounded q'=t/D, the max/min coordinate ratio can multiply by at most a. Hence boundary recurrence

    θ_(k+1) ≤ a(1−ε) θ_k + (a−1).

If δ<ε/(2−ε), coefficient a(1−ε)<1 and stationary bound is

    Θ = (a−1)/[1−a(1−ε)] = 2δ/[ε−δ(2−ε)].

For any initial θ≤Θ, every subsequent boundary error remains ≤Θ. Start the source from its exact fixed initial population once (a static model ABI row, not a mutable shadow). Filter the first block exactly from this row, then round. Before first rounding error0; afterward θ≤a−1≤Θ. For arbitrary differing initial posterior rows the first positive block establishes finite initial ratio bounds as in approximate reset; this implementation starts the declared original initial row, not arbitrary unknown prior.

For any θ≤Θ, normalizing the exact/approximate rows gives both pointwise domination directions with

    c=1/(1+Θ),   c q ≤ p ≤ q/c.

Any future nonnegative event from state preserves this ratio until another approximate update. Total variation ≤1−c. Every actual next-symbol prediction of the recurrent approximate filter therefore has probability ratio at least c relative to the exact full-history filter; both laws are normalized. Worst accumulated raw NLL penalty ≤T log2(1/c) on T observed symbols, not horizon-independent total logloss. The **state error** remains uniformly bounded independent of horizon. This differs substantively from summing compression losses without a contraction or retaining an ever-growing exact state.

## Block-positive exact no-shadow implementation

If b>1 and individual M_x have zeros, store only last rounded block-boundary tickets and pending raw block prefix of length≤b−1. To predict within a block, replay those pending symbols from the rounded boundary row (or original static initial row during first block). Nonnegative multiplication preserves finite ratio range/common support on positive columns, so the same bound holds at every partial-block prediction (no rounding there). A globally impossible observed raw word is refused before mutation; if exact posterior assigns positive mass, approximation's common support guarantees positive mass. At completed block, the admitted nonzero block transfer is strictly positive and supplies β,ε; round once. This is a fixed-size recurrent state, not a suffix of all earlier history or an exact posterior cache. Replayed temporary integers are explicitly counted.

Each rational M_x has a static common denominator d_x and nonnegative integer matrix B_x=d_x M_x. Filter posterior uses row proportional to v B_x and normalization sum; d_x cancels. At boundary start v is integer ticket vector (or primitive exact initial row), replay integer matrix-vector products for pending symbols, compute next symbol probabilities as

    p(x)=sum(v B_x)/(d_x sum(v)).

These sum1 exactly because original kernels do. Round actual completed block row v using integer divmod(D v_j, sum(v)), allocate remaining tickets by remainder. No exact original mutable p, no double/float shadow, no accumulated rational denominator stored between blocks.

For n>1 and chosen δ<1, every new ticket strictly positive and ≤D−(n−1). D=2^p therefore needs p bits/ticket (not p+1). Singleton state is implicit. Actual packed fixed memory:
- one initial/rounded flag;
- n·p bits for active tickets (zero padding while initial);
- ceil(log2 b) bits for pending block-prefix length0..b−1;
- (b−1) ceil(log2 A) raw symbol index bits, alphabet size A;
- final byte padding.
Pack/unpack validates exact ticket sum/support, canonical zero padding and possible pending history; mutable state is only tickets, flag, pending block. Static initial/kernel data and reference implementation host objects aren't included in this payload. Optional proof metadata not stored in runtime state.

Conservative temporary arithmetic bit bound: let R=max row sum of actual integer symbol matrices B_x. After at most b integer multiplications, sum(v) ≤ max(D,primitive_initial_sum) R^b. This bounds intermediate integer entries and ticket-round numerator by extra p bits, and query denominator by extra max bit length of d_x. Exact named width/replay bound computed without constructing R^b; arithmetic backend and static coefficients still real price. No hard host RSS/latency or GPU claim.

## Required low-bit precision from the declared target

For requested uniform event coverage c0∈(0,1), set θ0=1/c0−1. Solve Θ≤θ0 exactly:

    δ ≤ δ_max = θ0 ε / [2+θ0(2−ε)],
    D ≥ 1/(β δ_max).

Choose smallest power-of-two D satisfying this inequality (integer ceiling exact, previous power infeasible under this certificate). No user-chosen arbitrary bitwidth threshold. This is the minimal D for the stated sufficient uniform bound, NOT globally minimal precision for actual data or all representations. If actual packed payload or replay cap cannot fit, refuse/choose a different verified block certificate or stronger exact fallback. Exact target c0=1 not certified by this generic rounding bound (except singleton), exact positive quotient/rational state separate. All nonzero block products verified by previous approximate_reset source, potentially exponential preparation with explicit named multiplication cap. Certificate includes exact kernel identity and β; compile API binds to same model, checks chosen tickets' stationary guarantee. Direct construction trusts a genuine emitted certificate, not adversarial invented constants.

## Proper law and applicability

The source demonstrates infinite raw-stream kernels (all symbols modeled as ordinary observed bytes). For finite STOP documents, analogous pointwise event bounds require STOP within the declared positive/nonnegative output law and a separate termination proof (e.g. uniformly positive STOP floor preserved by relative coverage, or common horizon wrapper). Mere normalized next rows do not establish proper STOP. This filter cannot preserve latent semantic effects absent from the declared state/kernel, and strictly positive mixing may itself erase essential long-range information. When random access/effects need exact facts, the earlier memory lower bounds and exact fallback remain binding. The solution applies to genuinely contracting posterior components where finite error is an admitted resource compromise.

## Exact controls and actual prices

`pretrain_critic_quantized_filter_20261231.py`, restore previous `pretrain_critic_approx_reset_20261231.py` as approx_reset.py. Prior block compiler augmented with exact β and kernel identity, no change to earlier suffix certificate. 8,064 exact assertions across two constructed two-state/two-symbol processes, all length6 words, longer 128-byte discrepancy propagation, exact raw next row/relative spread and packed state roundtrip. Three additional ABI controls confirm valid compile and reject wrong-kernel certificate or fabricated target coverage. .321s tiny CPU control, no corpus.

For all-positive ε=1/3,β=1/4:
- target .9: D256 (8 bits/ticket), actual c59/65, 3B state.
- target .99: D4096 (12 bits/ticket), c1019/1025, 4B.
- target .999: D32768 (15 bits/ticket), c2729/2731, 4B.
For b=2 block-positive ε=1/4,β=1/8:
- target .9: D1024 (10 bits/ticket), c121/129, 3B.
- target .99: D8192 (13 bits/ticket), c1017/1025, 4B.
- target .999: D65536 (16 bits/ticket), c8185/8193, 5B.
These are conservative uniform mathematical guarantees, not measured natural quality or a claim low bits always beat exact state or suffix representation. E.g. at high precision the certified 4/5B posterior can use less fixed state than suffix 3/8B depending block type/target, but actual static weights, exact filtering/rounding and prep matter. Runtime selection should compare exact compact representation, this bounded state, and suffix reset under full resource/fidelity requirements.
