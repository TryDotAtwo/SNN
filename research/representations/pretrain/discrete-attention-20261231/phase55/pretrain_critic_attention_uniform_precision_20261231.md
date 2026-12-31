# Fixed fractional precision for positive normalized equivariant additive attention, with a deterministic state lower bound
2026-12-31. Independent general proof for the project's equivariant streaming attention and actual implicit orbit-basis implementation. No data, no new controls. Distinguish fractional precision from integer range, and uniform conditional/query fidelity from average stopped-law fidelity.

## General contraction-and-normalization theorem
Let feature vectors a(k), r(q) be in a finite-dimensional rational positive metric H≻0, with a fixed linear action T satisfying T^T H T≼H. For every admitted key, query and age require
  K(q,k,age)=<r(q),T^age a(k)>_H ≥ μ>0,
  ||r(q)||_H²≤Q²,  ||a(k)||_H²≤K²
with known bounds. Values v_i are probability rows over V outputs (onehot or fractional). Exact sum-state columns are
  S_t=Σ_{i=1}^t T^{t−i} a(k_i) v_i^T,
  z_j=<r(q),S_{t,j}>_H,
and the normalized output p=z/Z, Z=Σ_j z_j≥t μ for t>0. Empty memory has the separately declared fallback.

Use ordinary dyadic grid with p_b fractional bits for each coordinate of S, rounding each column of T S+a(k)v^T after each exact affine step. For one rounding, G/H norm error ≤δ=√(f tr H)·2^{-p_b−1}, where f=feature dimension, by λ_max(H)≤tr H and f coordinate errors each ≤2^{-p_b−1}. Since T nonexpansive, the error of each column after t steps is at most tδ, and
  ||z−z̃||_1 ≤ Q V t δ.
Clip negative approximate unnormalized coordinates to zero only at readout (true z≥0), obtaining z̃_+; this does not increase L1 error. If Q V δ<μ then Σ z̃_+>0. For any nonnegative z,b with positive masses Z,B,
  ||z/Z−b/B||_1 ≤ (||z−b||_1+|Z−B|)/Z ≤ 2||z−b||_1/Z.
Consequently
  TV(p,p̃) ≤ Q V δ/μ
uniformly in **all nonempty history lengths and admitted queries**, without contraction strictly below one and without a growing fractional precision schedule. Choose the smallest nonnegative integral p_b satisfying the exact rational squared inequality
  Q² V² f tr(H)/(4·2^{2p_b}) ≤ ε² μ²
for a specified 0<ε<1. This is a sufficient, not optimal, precision certificate. All actual rounding and input coordinate computation must obey the stated bound.

Why this differs from a single unnormalized phase memory: numerator absolute error may grow linearly, but so does the strictly positive normalizer. Do not instead round a running mean at fixed precision without new analysis; its per-step rounding errors can accumulate relative to bounded mean mass.

Fixed fractional precision is **not** fixed total physical bits. For a fixed feature metric/basis,
  ||S_{t,j}||_H≤t K, ||S̃_{t,j}||_H≤t(K+δ),
so each coordinate has magnitude≤t(K+δ)√((H^{-1})_{ii}). Fixed dyadic fractional bits plus O(log t) integer range per lane suffice; actual numeric constants, static coefficient bits, accumulator and transient arithmetic charged. No count needed to update the certified sum precision (empty flag suffices), but ages/direct-cache logic may need time. Adaptive new basis can have large inverse Gram even for bounded keys; then range constants are input-dependent and must be repriced, not a uniform O(log t) assertion across arbitrary rational keys.

## Representation invariance and polynomial kernel
In an actual implicit RKHS basis of feature vectors b_i, use H_{ij}=<b_i,b_j>; when new independent basis vectors appended, zero-padding old coordinates is an exact isometric embedding. If old basis spans a T-invariant subspace, its update remains the same vector after expansion. Thus apply the error induction in the common abstract metric, with newly chosen p_b satisfying the local error bound for the enlarged actual Gram. Increasing fractional precision never requires reconstructing previously lost bits. Direct fallback keys outside admitted basis contribute their exact masses, so denominator bound uses all t keys and the same or smaller error. If basis cap forces growing direct cache, no fixed-dimensional memory claim for that fallback.

For polynomial approximation of exp(dot) of degree P, use rational unweighted monomial coordinate vector φ(k) of all multiindices α with |α|≤P. At degree m, map L_m from coordinate monomials to the full tensor k^{⊗m} by duplicating one coordinate in each ordered-index tensor slot with that multiset. The rational feature metric
  H_m=(1/m!) L_m^T G^{⊗m} L_m
is SPD; H=direct sum of degrees. Since the underlying U preserves G, its monomial substitution T_m satisfies T_m^T H_m T_m=H_m. Inner product of φ(q),φ(U^age k) in this metric equals the truncated Taylor polynomial in q^T G U^age k. Query norm bound Q²_feature=Σ_{m≤P}(Q²_original)^m/m! follows directly. If polynomial relative approximation to exp on |dot|≤R has error η<1, a rational strictly positive kernel margin is
  μ=(1−η)·2^{-ceil(3R/2)},
since ln2>2/3. Then fixed-fraction quantization adds the certified uniform TV error relative to the **polynomial** attention; the prior positive kernel relative-to-exp approximation bound is charged separately, via triangle inequality. No claim of exact exp realization.

No dense tensor metric required just to verify conservative precision. Since tr(L_m^T L_m)=d^m and ||G||≤tr G,
  tr H_m ≤ (d·tr G)^m/m!.
Also H_m≽[1/(m!·(tr G^{-1})^m)] I because L_m^T L_m has diagonal multiplicities ≥1 and λ_min(G)≥1/tr G^{-1}. These rational scalar bounds give fractional p and integer coordinate ranges without expanding H. For diagonal G the exact monomial metric is diagonal, entry ∏ G_{ii}^{α_i}/∏ α_i!. An actual implicit basis allows tighter trace and coordinate bounds instead.

## Matching growth lower already for a constant kernel
Even the degenerate attention K=1 with binary onehot values forces growing deterministic state under the uniform query-history contract. Output probability of value1 after nonempty binary history equals the empirical proportion of ones. Fix ε<1/4. Suppose a deterministic time-homogeneous state observer with S possible states, no accessible external clock or history, approximates this output for every nonempty history of length≤H with TV≤ε.

Along 0^n there is a repeated state by n=S: choose repeated indices i<j≤S, p=j−i; n1=j≥1 is on the cycle. By determinism, state at every n1+kp is identical. Select n2 of that form with 9n1≤n2<9n1+p≤10S. Append the same 3n1 ones to both histories. The exact output probabilities are 3/4 and 3n1/(n2+3n1)≤1/4, so target rows differ by at least1/2. Approximate states/readouts are identical after the common suffix. Triangle inequality would require TV≤2ε<1/2. Both histories have length≤13S. Hence if H≥13S contradiction, or S>H/13. Fixed-width physical state bits are at least log₂ H−O(1). Ordinary exact numerator/denominator counters attain O(log H), and the sum-state fractional theorem generalizes their stable precision.

This lower is for the declared deterministic worst-history, no-free-clock observer only; it does not exclude finite stochastic latent state with continuous posterior prediction, a supplied external clock/history paid elsewhere, or expected/whole stopped-law approximation (the separate signed-grid theorem shows why those contracts differ). It is not a lower bound of Ω(log t) for every individual feature lane or arbitrary attention algorithm. It shows that fixed accumulator fractional bits are achievable and the growth of **some** persistent accessible state is genuinely necessary, even with a trivial positive kernel. A general resource selector should not conflate fixed-dimensional features with a fixed-width exact memory.
