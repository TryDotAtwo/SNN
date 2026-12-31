# Gauge-invariant projective contraction and actual SLM1 low-bit applicability
2026-12-31. Independent extension of uniform posterior quantization. One authorized **checkpoint-only** computation on frozen learned SLM1, no raw input/test body, no NLL reevaluation or fit. The positive theorem can be practically conservative; the actual result must not be called a low-bit success.

## Exact sharper contraction

In posterior filtering, multiplying a row by a positive diagonal matrix on the left of a transition (common per-state likelihood) or after a transition multiplies exact and approximate weights identically and leaves their coordinate ratio spread unchanged. Thus decompose a positive raw transfer M=diag(row sums)·A with row-stochastic A, apply emission first, then use A's min-column ratio rather than M's unscaled ratio. The posterior coordinate floor is β=min A_ij as before. This alone removes artificial deterioration caused by raw-event likelihoods varying across states.

A stronger invariant is the classical projective cross-ratio

    κ(M) = max_(i,l,j,k) [M_ij M_lk/(M_ik M_lj)] ≥1,

unchanged by arbitrary positive row and column scalar factors. Compute exact max/min row ratios for every column pair (O(n^3) comparisons); choose global max κ over actual positive symbol/block transfer set.

Proof of useful contraction in *relative ratio spread*, without transcendental arithmetic. For current unnormalized positive rows u,v, each updated coordinate ratio R'_j is weighted average of R_i=u_i/v_i under probability w_j(i) ∝v_i M_ij. For any pair w_j,w_k the max/min of their coordinatewise likelihood ratios is at most κ. If two probability rows have ratio range [l,U], mean ratio1, and U/l≤κ, their TV is at most (U−1)(1−l)/(U−l): bound the convex positive part of R−1 by chord between endpoints. Maximize this over U≤κl: at U=κl and l=1/sqrtκ, giving

    TV(w_j,w_k) ≤ τ=(sqrtκ−1)/(sqrtκ+1).

The weighted-average difference |R'_j−R'_k|≤τ·spread(R); min ratio cannot decrease. Hence projective relative spread θ=(max R/min R−1) contracts by τ. This is an elementary derivation of the relevant classical Birkhoff/Dobrushin bound; not a novel positive-matrix theorem. It is also true when reference v has zeros by restricting its support after a preceding positive block. For two arbitrary initial rows, the first positive transfer's relative ratio range is at most κ, since normalized output pairwise column ratios are each weighted averages of row column-ratio values.

For largest-remainder rounding after each positive block, δ=1/(Dβ), a=(1+δ)/(1−δ), and prior proof gives

    θ_new ≤ a τ θ_old + (a−1).

Write s=sqrtκ. If δ s<1, the uniform stationary upper simplifies exactly:

    Θ = (a−1)/(1−a τ) = δ(s+1)/(1−δ s).

For requested c0 in (0,1), θ*=1/c0−1. Required Θ≤θ* iff

    D β θ* ≥ (1+θ*) sqrtκ + 1.

This automatically implies stable δ s<1. To decide without computing any rounded square root, set x=Dβθ*−1; require x≥0 and x²≥κ(1+θ*)². Every term rational. Monotone search gives the **smallest power-of-two D for this exact sufficient cross-ratio certificate**, not true minimum precision over all state representations. Runtime is same integer-ticket Filter with optional crossratio proof; no latent exact shadow.

Scope block positivity and typed effects as previous theorem. Positive diagonal projective scales do not alter contraction, but general choice of positive representation can alter β,κ. Only all-future observable law/typed guarantees are intrinsic. Uniform contraction implies impossibility of arbitrary persistent fact retention through same positive mixing suffix: if K earlier equiprobable distinct messages have pairwise future-law ratio ≤1/c, any decoder success≤1/(Kc) (disjoint correct regions, one reference law). Thus isolate deterministic/reference memory from contracting probabilistic state rather than smoothing all reasoning state.

## Actual frozen learned SLM1 applicability

Original 8553-byte CP SHA de61cd6c051ed784ef95395c9315cb340ddd841e6f25e148b684c30cdf528c37, from prior authorized weights-only architecture result. 23 latent states,23 ops,101 explicit raw bytes + one uniform OOV category, fixed DOC256 external reset. Every actual raw transfer rational M_x[s,t]=E_sx Σ_o G_xo T_o[s,t] is positive. OOV scalar division cancels all examined projective ratios/floors. Compute exact row-normalized A_x=Σ G·T once using actual integer denominator LCM across operations per source state, row denominators/gcd, then exact raw column ratio, normalized column ratio, β and cross ratio. No raw source observations or new fit.

Observed weights-only constants:
- ε of full joint kernel min column ratio ≈1.90489094693e−11.
- ε after remove row emission scaling ≈1.98391542266e−6.
- β ≈1.98258434186e−6.
- exact κ≈1.07368527962e9 (sqrt around32767).
- max normalized integer row numerator/denominator width310 bits; full joint entry Fraction width326 bits, so dense exact coefficient precomputation is not a free low-bit arithmetic backend.
1,135,464 actual column-ratio comparisons, full CPU1.269s, verified CP SHA; exact fractions and finite witness coordinates in JSON. No probability/accuracy claim.

Same previously declared uniform comparison targets, **not an acquired SLA or data-chosen bit threshold**:

| Per-event coverage target | Tickets bits using raw ε | using row-normalized ε | cross-ratio proof | cross packed scoring state |
|---|---:|---:|---:|---:|
|0.9|59|43|38|110 B|
|0.99|63|46|41|118 B|
|0.999|66|49|44|127 B|

Packed state only 23 lanes+first-state flag, one-symbol blocks; exact source model coefficients, runtime and external reset ABI separate. This is **negative for the desired small 2/4/8-bit uniform posterior guarantee on this actual learned model**, even with substantially stronger gauge-invariant method. It does not establish that low-bit approximate state fails on typical text or that another representation cannot certify it. Exact posterior might require unbounded rational widths; generation by sampled latent state index is different semantics from full predictive filtering/scoring, not a fair memory comparator. Good next step must exploit actual more informative reachable/observable structure or train intrinsically stable components, not claim stronger bits from this loose universal certificate.

## Executable artifacts

`pretrain_critic_slm_crossratio_20261231.py` performs sole actual checkpoint arithmetic; source exact geometry and resource formulas, no body access. Updated generic approx_reset helper optional cross-ratio computation, and quantized_filter optional exact square-test route. 1,792 targeted exact constructed recurrence checks on previous two positive/block-positive model types, no new dataset: c=.99 reduced D4096→2048 on positive (3B), D8192→4096 on block-positive (4B). Prior 8,064+3 ABI controls remain unchanged. Source-only proof, no timing claim.
