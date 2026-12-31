# Observable predictive reset existence is undecidable over the entire raw alphabet
2026-12-31. Independent strengthening of the predictive-reset theorem (experiments lane). No data, no fit. The earlier reduction needed a declared action-only marker alphabet and separate probe symbols. The construction below removes that restriction and retains one positive initial distribution.

## Exact statement and classical premise

Let M_x be finite rational nonnegative joint observation/hidden-state kernels, with Σ_x M_x 1=1, and one positive normalized initial row α. For raw word w, prefix mass is α M_w 1, and two positive histories are predictively equivalent if all their normalized future raw continuation probabilities agree. A **universal predictive reset** is a nonempty raw word w such that for every positive history h for which hw is possible, normalized future after hw is the same (independent of h). Require w possible. There is no total algorithm deciding existence of such a word over the **entire given raw alphabet**, even for:
- five hidden states;
- one strictly positive initial row;
- twenty raw symbols, each kernel strictly positive entrywise;
- a proper infinite-stream raw cylinder law (not a finite STOP-source premise).

Use the classical integer matrix mortality problem: given six 3×3 integer matrices D_i, does some nonempty finite product equal zero? Undecidable (Cassaigne, Halava, Harju, Nicolas, *Tighter undecidability bounds for matrix mortality, zero-in-the-corner problems, and some other matrix problems*, arXiv:1404.0644). No claim new priority for matrix mortality or general observable-operator rank methods. This is a concrete reduction to the fully observable predictive-reset decision, not just concentration onto one hidden state.

## Positive 3-level block embedding

Let n=3, m=n+2=5, and choose real/rational column coordinates with basis B:
- first column 1 (constant);
- first n zero-sum columns v_j=e_j−e_m (signed);
- final zero-sum column v_(n+1)=e_(n+1)−e_m (seed).

B is invertible: its inverse C has first row v=1ᵀ/m and remaining rows e_jᵀ−v. In physical coordinates J=1v=B diag(1,0,...,0) C has all entries 1/m.

In block sizes (1,n,1), for each action i use a finite signed template

    P_i = diag(0, D_i, 0).

For each probe use a fixed diagonal template diag(0,I_n,1) plus one signed off-diagonal perturbation, in ± pairs:
- n signed-observation pairs at coordinate (signed j, constant);
- one seed-observation pair at (seed, constant);
- n reachability pairs at (seed, signed j).

All perturbations are unit entries; total symbols K=6+2(n+1)+2n=20. Use a=1/K and exact rational

    H=max_{x,i,j}|(B P_x C)_{ij}|,
    ε=a/[m(1+H)] >0,
    M_x = a J + ε B P_x C.

Every actual entry is at least a/m−εH=a/[m(1+H)]>0. The sum of all template first columns is zero, because the action first columns vanish and observation ± pairs cancel; therefore Σ M_x 1=Ka1=1. These are genuine strictly positive symbol kernels, not a signed model treated as probabilities. Every finite raw word is possible.

In basis B, transfer T_x=C M_x B has block lower-triangular form

    action:  diag(a, ε D_i, 0);
    probe:   [[a, 0, 0],
              [c, ε I_n, 0],
              [d, eᵀ, ε]],

where exactly one of c,d,e is ±ε coordinate. The lower-left perturbations are actual observation/reachability information while the central signed block is never altered by them.

## One initial context; full observable and reachable row spaces

Take initial row in basis coordinates r=(1,0_n,η) with η=1/(2m), and physical α=r C. It sums1 and is strictly positive: α=v+η(e_(m−1)ᵀ−v), v_i=1/m.

Full reachable span follows from actual zero- and one-symbol history rows:
- r T_i=(a,0_n,0) for any action gives pure mass row.
- Differences between reachability ± probes give r(T_+−T_−)=(0_n's mass coordinate, 2ηε e_jᵀ,0), covering every signed row.
- r minus pure mass gives the seed row.
Thus every hidden row coordinate is linearly reachable, even from this single positive context, although no initial state label is externally supplied.

Full observable column span follows from 1 (first basis coordinate) and actual one-symbol continuation columns. Observation probe ± pairs have

    (T_+−T_−) e_constant = 2 ε e_j

in each signed and seed coordinate. Hence two probability rows give the same normalized future observable law iff they are the same normalized hidden rows: continuation probabilities separate them exactly. No hidden unobservable signed degree is available to defeat the rank argument.

For any word w, its post-marker actual unnormalized reachable rows have full span multiplied by M_w; normalize each by positive mass. Common normalized future iff post-marker rows are all proportional, iff rank(M_w)=1. Strict positive kernels exclude rank0 and impossible word. This uses observable predictive equality, not merely ordinary matrix rank on an unobservable latent representation.

## Entire-alphabet mortality equivalence

For an arbitrary nonempty raw word w, including any probe symbols, its transformed product T_w remains block lower triangular. Its leading (1+n)-square principal submatrix is

    [[a^|w|, 0],
     [*, ε^|w| D_u]],

where u is exactly the subsequence of action symbols obtained by deleting probes (empty product I_n). Its rank is 1+rank(D_u), because the top-left scalar is nonzero. Consequently rank(M_w)=rank(T_w)≥1+rank(D_u). If rank(M_w)=1, D_u=0 and u is nonempty. No mixed action/probe marker can be a false reset in a nonmortality instance.

Conversely, if a nonempty action product D_u=0, choose w=u (no probes). The action-only block product is exactly diag(a^|u|,0_n,0), hence rank1 and a possible universal predictive reset. Together these prove

    exists nonempty raw marker over ALL 20 symbols with common normalized future
    iff exists nonempty integer matrix product equal zero.

This handles the problem even though the user is not told which raw symbols are probes. The construction is effective finite rational data. Positive source/full reach/full observation are directly proved, not empirical rank estimates. The single initial context is important: one need not rely on external diverse source rows.

## Consequence and scope

There is no general terminating optimizer/certificate that always finds an observable reset marker or proves none exists for these raw laws. Honest finite shortest subspace search can find a correct witness, or prove absence if its actual finite reachable quotient exhausts; unbounded rational subspace families may require unresolved status. Positive kernels still guarantee any fixed marker recurs almost surely in finite expected time (finite states and finite positive per-symbol lower bound), so this no-go remains even when every found marker would define a proper regenerative raw record law. It does not claim latent semantic state identification or inability to find useful markers in natural data; regeneration itself may produce only one source population and not satisfy anchor-rank requirements.

Restricted symbol alphabet, bounded marker length, deterministic finite-state synchronization, or a declared finite reachable subspace graph have different decision questions. Fixed five-state size and 20-symbol alphabet are established; binary alphabet or bounded primitive denominator/bitwidth not claimed (input integer matrices imply growing coefficient bounds).

## Executable source-only control

`pretrain_critic_all_symbol_reset_20261231.py` implements the actual rational conjugation, positivity/normalization, independent exact full reachable and observable rank from only zero-/one-symbol witnesses, and checks arbitrary mixed products. Two constructed six-generator menus, one with an explicit two-action mortality product and one all invertible, each produce 5 states, 20 strictly positive symbol kernels, one initial context. 916 exact product controls compare rank of actual physical and block transfer, strip probes and verify the rank lower bound; action-only products attain equality. Mortality case has 32 resets among action words of lengths1–3 and 13 among 200 deterministic-seed mixed draws; invertible control zero. These counts are finite implementation tests, not the proof of undecidability. CPU ~1.926s, no data, no fit/GPU.
