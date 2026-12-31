# Exact length criterion for finite-state approximation in teacher whole-law KL

31 December 2026. Independent theorem, no corpus, simulation, or fit. Scope: arbitrary proper law P on the finite words A* of a nonempty finite alphabet, word length L. Approximants Q are proper, time-homogeneous probabilistic finite automata: a finite hidden state set, an initial probability row, nonnegative matrices for each emitted symbol, and a nonnegative STOP vector, with normalized rows. Hidden state probabilities may be real and exact; no restriction to deterministic updates or rational parameters for the lower bound. No external clock or access to an uncounted history. This includes any finite physical state randomized homogeneous generator with fixed finite output per transition. Divergences are for complete stopped words.

## Main theorem
The following are equivalent:

1. E_P L < infinity.
2. There is some proper finite-state Q with D(P || Q) finite.
3. For each epsilon > 0 there is a proper finite-state Q with D(P || Q) < epsilon.

The equivalence still holds if the approximants in (2,3) must have strictly positive rational initial probabilities and transition/STOP entries. The number of states may depend on P and epsilon. This is an approximation existence theorem, not an effective arbitrary-source learning algorithm.

### Necessity (2 implies 1)
Trim unreachable hidden states of Q. Properness from the initial row implies a.s. STOP from each reachable state (otherwise following a positive-probability path to it leaves positive nontermination). In particular each has a finite positive-probability STOP path. By finiteness there exist m >= 1 and a > 0 such that STOP within the next m transitions has probability at least a from every reachable state. Thus Q(L >= km) <= (1-a)^k (up to the harmless indexing of STOP), and E_Q exp(t L) < infinity for some t > 0.

For bounded f, D(P||Q) >= E_P f - ln E_Q exp(f), by nonnegativity of divergence to the tilted law exp(f) Q / E_Q exp(f). If P is not absolutely continuous with respect to Q the divergence is already infinite. Take f=t min(L,N) and let N grow. Monotone convergence yields D(P||Q)=infinity whenever E_P L=infinity. This avoids any cancellation of infinite entropies. The elementary entropy inequality is the Gibbs/Donsker–Varadhan bound; see Donsker and Varadhan, Communications on Pure and Applied Mathematics 28 (1975), DOI 10.1002/cpa.3160280102 for the classical variational theory.

### Sufficiency (1 implies 3)
For horizon H take the actual finite prefix tree of P up through depth H, using its exact conditional emission and STOP probabilities at depths < H. On reaching any live prefix of length H, switch to one common finite-state fallback: STOP with probability 1/2, otherwise emit an independent uniform alphabet symbol. The conditional fallback probability of suffix s is 2^-1 (2|A|)^-|s|. Thus Q_H is proper and matches P on all short words and every length-H survival prefix; all P-positive words have Q_H-positive mass. By conditional KL decomposition,
D(P||Q_H) = sum_{h: |h|=H} P(prefix h) D(P(suffix | h)||fallback)
 <= P(L>=H) ln 2 + E_P[(L-H)_+] ln(2|A|).
The two terms tend to zero for finite E_P L. The inequality follows by dropping nonpositive sum p ln p from suffix divergence; cross entropy is finite. Finite conditional prefix probabilities may be irrational or unknown; this proof establishes existence.

For strictly positive rational approximants: approximate the finite trie/fallback row and initial distributions by rational ones with each formerly positive entry >= (1-delta) times its old value. This is possible by finite simplex density. Then add a further rational uniform full-support leakage mixture to every hidden transition/STOP row and the initial row. The resulting full-support rational model Q' satisfies Q'(w) >= c^(|w|+2) Q_H(w) for any prescribed c<1 sufficiently close to one. It is proper because the finite STOP floor is positive. Therefore D(P||Q') <= D(P||Q_H) -(E_P L+2) ln c, arbitrarily close to the trie bound. No density claim under a fixed model-independent lower probability floor, fixed state cap, or fixed code cap.

### Contrast with TV and finite entropy
For every proper P, with no moment assumption, the same finite prefix tree and fallback satisfy TV(P,Q_H) <= P(L>=H) -> 0. Thus a.s. STOP and arbitrarily small complete-law TV are insufficient for approximability in expected raw log-loss.

An explicit rational one-symbol law has STOP hazard at depth n equal to 1/(n+2). Then P(L=n)=1/((n+1)(n+2)), survival P(L>=n)=1/(n+1), a.s. STOP, finite Shannon entropy, and infinite expected length. An unbounded integer counter (O(log n) dynamic bits) realizes it exactly. Every homogeneous finite-state proper Q incurs infinite D(P||Q), even though the TV can be arbitrarily small. This illustrates a genuine resource/quality distinction, not an arithmetic-specific limitation. A free external clock could supply the counter; such access is outside the finite-state ABI.

## Optional symmetric divergence criterion (full-support P)
For full-support P, arbitrarily small *both* D(P||Q) and D(Q||P) with finite-state proper Q are possible iff (i) E_P L<infinity and (ii) for some 0<theta<1/|A|,

  sum_{w in A*} theta^|w| [-ln P(w)] < infinity.

Necessity of (i) is above. A finite Q with finite forward KL must itself have full word support. Let r>0 be the minimum of its positive initial/transition/STOP entries, decreased if needed to r<1/|A|. Every word has at least one positive finite hidden path, hence Q(w)>=r^(|w|+2). Its finite expected length implies finite entropy, e.g. by comparison to the independent geometric word law. Finite reverse KL therefore implies finite E_Q[-ln P(w)], which bounds the displayed weighted series for theta=r.

Conversely let q_theta(w)=(1-|A| theta) theta^|w|; the series makes D(q_theta||P) finite. Set epsilon_H=P(L>=H) and take Q_H=(1-epsilon_H) P(.|L<H)+epsilon_H q_theta. For H with 0<epsilon_H<1 it is a finite-state mixture of a finite supported law and a geometric iid source. Forward divergence is bounded by epsilon_H ln(1/epsilon_H) plus the cross entropy of the tail against q_theta, because short-word Q_H>=P and long-word Q_H>=epsilon_H q_theta. This tends to zero by finite mean. Reverse KL convexity gives D(Q_H||P) <= -(1-epsilon_H) ln(1-epsilon_H)+epsilon_H D(q_theta||P), also tending to zero. (If desired strictly positive rational approximants, this last symmetric claim does not itself prove approximation under that extra constraint; the main one-way theorem does.) Full unary P(n) proportional to exp(-exp(n^2)) has finite mean but fails every theta. A finite truncation gives small reverse KL alone; it cannot produce finite forward KL on full support.

## Architectural consequence
A finite mean certificate is not just a convenience for signed/recursive whole-law KL quantization: without it, even unrestricted finite-state approximants cannot achieve any finite teacher KL. Conversely finite mean is sufficient at arbitrary finite capacity, but does not bound the required model/state bits or inference cost at matched accuracy. Uniform conditional approximation is different (the earlier signed phase rank-three obstruction applies despite finite mean). Neither finite-sample evidence nor a.s. STOP alone certifies finite mean; a structural drift, horizon/tail, or other proven moment criterion is necessary for a universal certificate. Do not infer raw or answer quality from this theorem, and do not infer symmetric divergence from a one-way teacher bound.

## General admission obstruction even with promised properness
Finite expected length is itself undecidable for unrestricted finite-description causal integer/rational arithmetic predictors, even when every local STOP and raw symbol probability is strictly positive and a.s. STOP is promised. This sharper fact prevents a complete general admission test for finite-state whole-KL approximation.

Given a Hilbert tenth decision instance over nonnegative integers, use a finite conjunction of quadratic equations E_j(N)=0 by introducing multiplication auxiliary variables, and the nonnegative integer polynomial P(N)=sum_j E_j(N)^2 (degree at most four in N). It vanishes exactly at a solution. This is the usual elementary polynomial reduction from systems of equations; the nonnegative-integer undecidability follows from Matiyasevich's theorem (see Matiyasevich, Diophantine representation of enumerable predicates, Math. USSR-Izv. 5 (1971), 1–28, DOI 10.1070/IM1971v005n01ABEH001004). No fixed number of variables, alphabet size, or physical memory cap is asserted.

Use alphabet {a_1,...,a_m,#}. Initially sample each variable symbol with probability 1/(2m), STOP with probability 1/4, and # with probability 1/4. Accumulate N_i counts until first #, then freeze them. This first phase has finite mean; every tuple N is reached before # with positive probability. If # is emitted, start a second phase at depth n=0 with STOP probability

  h_n = [1+P(N)(n+1)]/[n+2+P(N)(n+1)].

Its remaining mass is divided uniformly among all raw symbols, and n increments after any symbol. No test for P(N)=0 is needed as a branch. All local probabilities are strictly positive rational. If P(N)=0 then h_n=1/(n+2), the proper harmonic-survival law above, with infinite mean. If P(N)>=1 then h_n>=1/2 and the tail has uniformly finite mean. Thus every constructed source stops a.s., and its mean is finite iff the equations have no solution. Any total finite-mean decision method on this promised proper class would decide Hilbert tenth. Combined with the main theorem, no complete general algorithm can decide whether such a teacher admits even one finite-state approximant of finite forward KL.

This is a statement about unrestricted precise causal count/ratio programs, not fixed finite-state PFAs, nor a proof that a particular finite-mean certificate or architecture cannot work. A linear potential in a finite geometry is a sufficient check; the abstract nonnegative remaining-length expectation satisfies the Bellman equality and is finite exactly when the reachable teacher has finite mean, but need not have that geometry or any effective finite certificate.