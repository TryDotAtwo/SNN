# Finite autonomous memory and normalized lag attention: a general obstruction and constructive boundary

Independent critic, 2026-12-31. Motivation: expressive low-bit pretraining with learned memory and positional structure. This strengthens the separate irrational rotary-kernel obstruction under its same autonomous finite-state/no-external-clock contract. It does not rely on linear sketches, irrational frequencies, blank inputs, arbitrary real precision, or supplied Transformer architecture.

## Setup and exact quantifiers
A raw stream carries one binary payload per ordinary time tick, with all key/query symbols otherwise identical. After n≥1 ticks, the target predicted binary distribution has probability of 1
  a_n(x)=sum_{i=1}^n K(n-i+1) x_i / S(n),  S(n)=sum_{d=1}^n K(d),
for a fixed positive scalar lag kernel K(d)>0. Every binary stream is legal. Readout is after the writes (a shift of lag indexing changes nothing). We ask for a single autonomous decoder with a fixed finite number of states, no reread or externally provided absolute clock/history, whose output distribution approximates this target uniformly over **all finite input histories of arbitrary length**. A stochastic decoder is allowed a fixed homogeneous transition kernel per raw input symbol and a state-dependent randomized output. All data-dependent information affecting subsequent transitions is part of its finite state; an uncounted correlated random tape or externally varying transition rule is outside the contract. Compare expected TV if randomized (or directly its marginal output law); TV for binary distributions equals absolute probability difference.

Assume:
1. S(n)→∞.
2. For every fixed positive integer N, there are arbitrarily large h with
   (S(h+N)-S(h))/S(h+N)→0.
The simpler usual sufficient condition is a limit zero for every fixed N. Both hold for any bounded-above positive nonsummable K (in particular strictly positive uniformly bounded nondecaying softmax rotary kernels and constant uniform attention).

## Theorem: sharp uniform minimax error 1/2
Every such finite autonomous decoder has sup over finite raw histories of expected TV error at least 1/2. The no-information constant output Bernoulli(1/2) attains 1/2. Thus increasing the fixed state budget to any finite number of bits cannot provide nontrivial uniform approximation over unbounded histories.

Proof. Consider x=1^N 0^h, one ordinary payload per tick. Exactly
   a_{N+h}(x)=(S(h+N)-S(h))/S(h+N).
For any fixed h, assumption 1 gives limit 1 as N→∞. For any fixed N, assumption 2 gives arbitrarily long zero suffixes where the same target tends to 0.

Deterministic finite state: there is an unbounded subsequence N_j for which the state after 1^{N_j} is the same s. For every fixed h, the prediction from s after h zeros is independent of j. Uniform error ε would force this prediction ≥1−ε by taking j→∞. Fix any one of those finite N_j and then let h tend through the subsequence from assumption 2: the prediction is still ≥1−ε while the target tends to zero. Hence ε≥1−ε.

Stochastic finite state: the distributions μ_N of state after 1^N lie in a compact finite simplex. Choose N_j→∞ with μ_{N_j}→μ in TV. Let M0 be the fixed stochastic state transition under input 0 and r the vector of expected output probabilities of 1. For any fixed h, μ_{N_j} M0^h r→μ M0^h r. Uniform expected TV≤ε implies the marginal expectation is within ε of the target by Jensen, hence μ M0^h r≥1−ε for every h. Choose a single finite j with TV(μ_{N_j},μ)≤δ; for every h, Markov contraction and bounded r imply μ_{N_j} M0^h r≥1−ε−δ. Now fix that N_j and choose h arbitrarily large along assumption 2. The target→0, so ε≥1−ε−δ. Arbitrary δ→0 proves the bound. No periodicity, phase equidistribution or spectral assumptions needed. The order of limits is essential: choose fixed h to infer all output values of the limiting state, then choose a fixed finite prefix and sufficiently long suffix. This is a supremum lower bound, not a statement about error on every string length.

## Constructive converse for summable kernels
If S(∞)=sum_{d≥1}K(d)<∞, for any ε>0 choose W such that tail mass sum_{d>W}K(d)/S(∞)≤ε (or a certified rational upper tail bound). Store the last W binary payloads and the initial length up to W, all finite, no external clock. For n<W use the complete exact observed history; for n≥W emit the normalized recent-window law
   a^W_n= sum_{d=1}^W K(d) x_{n-d+1} / S(W).
The exact full law is a convex mixture of this recent law and the discarded tail law with tail weight (S(n)-S(W))/S(n) ≤ (S(∞)-S(W))/S(∞)≤ε. Therefore TV≤ε for every history and length. If output coefficients are required finite rational, approximate the finite normalized W-lag rows uniformly within an allocated error margin; finite alphabet and W make a finite state/output table. Alternatively use exact admitted rational weights and charge bit lengths/normalization. No claim the naive shift register is the optimum implementation; ordinary API may choose recurrence, compression, or fallback given error/resources.

In particular for the entire class of positive nonincreasing lag kernels, there is a sharp qualitative dichotomy: uniform arbitrarily small error with finite autonomous state is possible iff K is summable. Nonsummable nonincreasing K is bounded above and satisfies conditions 1–2, so no ε<1/2. For arbitrary nonmonotone nonsummable kernels only the stated relative-increment condition gives the lower bound; e.g. exponentially growing old-age weights violate it and can behave differently. This is not a universal classification of all kernels.

## Interpretation
- Ordinary uniform attention K=1 already has the obstruction; irrational RoPE time modulation is not needed. Bounded positive exp(A cos dθ) has it for rational or irrational θ at any finite A.
- The theorem concerns fixed finite autonomous physical state, not real registers with unlimited precision, not read-access to full raw history, not an external unbounded position counter or time-dependent sampler, not bounded-context approximation or typical-data average loss. A reservoir sampler with a free time-dependent 1/t rule is outside the contract; a growing or approximate clock must be charged and validated separately.
- This is not a lower bound on reasoning models in general. It identifies why learned memory cannot be assumed to reproduce nonforgetting normalized attention uniformly with a fixed low-bit state. A meaningful alternative is learned finite/summable forgetting with explicit tail-quality certificates, adaptive sparse exact memory with growing budget, or a different predictive operation law where actual required information is compressible. Compare full cost to quality on target distributions, not just architecture form.
- The proof is elementary compactness/contraction, not a novelty/priority claim. It subsumes the separate phase-specific finite-state obstruction under the same assumptions.

Clock caveat is sharp for the marginal-output criterion: for K=1, an external exact time t plus a one-bit reservoir that replaces its payload with probability 1/t after each observed write has exactly uniform-history Bernoulli marginal. The unbounded time/transition rule must be counted; this does not contradict the autonomous finite-state theorem. If one instead demands expected TV of each realized stochastic state distribution rather than marginal sample law, reservoir sampling is not that guarantee. State and output-error contract must be explicit.

Finite key/query extension (jointly discussed with architecture): for fixed finite sets q,k and positive bounded W_{qk}(d), if any fixed q satisfies sum_d max_k W_{qk}(d)=∞, finiteness of keys implies some fixed k has divergent sum, so the binary lower bound applies with that constant query/key. If every q has finite sum of max weights, store W most recent key/payload pairs; denominator includes at least min_k W_{qk}(1)>0, and uniform discarded mass ≤ [sum_{d>W}max_k W_{qk}(d)]/min_k W_{qk}(1). Choose W simultaneously for all finitely many q. This is a general multiple-key sufficient/necessary qualitative dichotomy under bounded positive lag weights and arbitrary binary payloads; learned restricted inputs or value maps that cannot express two distinct payloads need separate conditions. No claim exact optimum or hardware speed.
