# Exact uniform suffix-memory criterion for finite recurrent probability models, with a frozen natural-data checkpoint witness

31 December 2026. Independent mathematical result and one weights-only control. No new fitting, raw text, or heldout access. The scope is the exact conditional law, not downstream reasoning or expected raw loss.

## General theorem

Let a finite deterministic recurrent predictor have reachable states S, initial state s0, a probability row p_s on finite emission alphabet A, and deterministic transition T(s,a) after observing a. A transition is allowed when p_s(a)>0. We compare models that, for a fixed finite depth L, use only the last L observations (or the entire history with its BOS marker if shorter). Any phase observable to both models can be included as a finite public state. No uncounted history, recurrent state or external nonperiodic clock is available to a suffix-only model. All comparisons concern reachable histories, not impossible observations.

For each nonempty set U of recurrent states let
R(U)=min_{q in probability simplex} max_{s in U} TV(p_s,q).
This is a Chebyshev radius, not generally half the diameter. With rational rows it is an exact finite linear program: constrain nonnegative q summing to 1, one absolute-value linearization per state/symbol, and each summed absolute difference at most 2R.

For a common suffix w, let T_w(S) be the set of states obtained by reading w from any reachable starting state along positive-support paths (delete paths that cannot emit the next symbol). This finite set is exactly the possible recurrent states among histories ending in w. The best achievable uniform next-row TV error with suffix depth L is
E_L=max_{w in A^L, T_w(S) nonempty} R(T_w(S)),
where a maximum of the empty family is zero. Short histories can be represented exactly with their BOS marker. Necessity is immediate because one suffix row has to serve every recurrent row in its state set. Sufficiency chooses the Chebyshev center for each possible suffix, independently; unreachable suffix rows can be arbitrary proper rows. The representation/table cost is not free. Phase-conditioned versions start in the appropriate reachable phase set and update that phase with the suffix.

The sequence E_L is nonincreasing: retaining one more observation refines the suffix classes. Construct the finite subset transition graph from S, with edge U -> T_a(U) for every nonempty successor. Call a reachable vertex recurrently reachable if some directed cycle on a path from S can be followed by a path to that vertex. Then
inf_{L finite} E_L = max_{U recurrently reachable} R(U),
attained at some finite L no larger than the number of reachable graph vertices (at most 2^{|S|}-1), with empty maximum zero.

Proof: any path of length at least the number of vertices repeats a vertex, so its final vertex is recurrently reachable. Conversely every recurrently reachable U is reached by suffixes of arbitrarily large lengths, by repeating the cycle. Thus E_L is at least R(U) for arbitrarily large L and, by monotonicity, for every L. These facts give both bounds and attainment. The graph can be exponentially large; no efficient universal construction or small checkpoint claim follows.

In the exact case epsilon=0 there is a sharper polynomial graph criterion. Use pairs (s,t) of arbitrary individually reachable states; retain an edge (s,t)->(T(s,a),T(t,a)) only when the symbol is possible in both. Mark the pair bad when p_s differs from p_t. A finite exact suffix model exists iff no directed cycle can reach a bad pair. In the binary-output case the same criterion decides uniform approximation at tolerance epsilon, marking pairs with |p_s(1)-p_t(1)|>2epsilon. Indeed the interval midpoint is the exact Chebyshev center for binary rows, and half the maximum pair distance is their radius. The same cycle proof now gives a depth bound |S|^2 and the sharp best uniform binary error equal to half the largest row discrepancy among pairs reachable from a cycle. For a larger alphabet, pairs give necessary lower bounds (diameter/2), not complete approximation sufficiency; the subset/LP criterion is exact.

This characterizes whether the extra recurrent state is expressible by bounded suffixes at all, without training or assuming a distribution of history lengths. It says nothing alone about average KL: rare suffix ambiguity may have negligible mass. The implicit state and table costs of a general finite-state model are different from the actual suffix code.

## Frozen phase56 checkpoint: actual non-finite-suffix conditional law

The authorized recurrent checkpoint has the frozen 65,135-byte CTP1 base plus a 38-byte RFA1 module. Its actual portable reader was called once on these two checkpoint files only. No raw/event/arena files were opened. The base has maximal suffix depth 44 bits and positive KT odds on every route. The residual state K=2 is one bit, starts 0, and is updated only at each complete byte. Every byte other than 13 and 156 acts as identity; byte 13 maps both states to 1, byte 156 maps both to 0. The head odds multipliers (u,v) by phase are:
- state 0: ((15,7),(94,111),(73,80),(1,1),(81,74),(23,22),(81,89),(1,1));
- state 1: ((93,127),(1,1),(109,103),(31,32),(93,95),(1,1),(1,1),(124,127)).
For common base probability b of bit 1, the emitted probability is u*b/[v*(1-b)+u*b]. All bit probabilities are strictly between 0 and 1, so every finite history below is in support.

For any integer k>=7, compare the equal-length histories
h0 = byte(156) + byte(0)^k,
h1 = byte(13) + byte(0)^k.
The base has the same complete suffix context and phase after both histories, since 8k>44. Their residual states are respectively 0 and 1. Additional neutral zero bytes preserve both facts, independently of k.

At their byte boundary, the verified common base probability of the first bit being 1 is b=33613/33614. The two actual RFA probabilities are 504195/504202 and 3126009/3126136. Their exact TV gap is 21075351/788102011736. In particular, any single fixed finite-depth raw-byte suffix model has uniform next-byte TV error at least 21075351/1576204023472: for any L choose k>=max(7,L); identical last L bytes and the same length force the suffix-only prediction to be identical, and projecting the next byte onto its first bit lower-bounds TV.

There is a larger bit-level conditional witness at phase 2. Extend both histories by two zero bits. The base is still identical (now b=166837/176466); the actual RFA rows have P(1)=12179101/12949421 and 18185233/19177020. Their exact TV difference is 1929374641073/248331305505420. Hence any fixed-depth bit suffix predictor (even with public phase and external current length) has worst conditional TV error at least 1929374641073/496662611010840, approximately 0.00388468. For any finite suffix depth choose k large enough; both histories have the same length and public phase. This lower bound also holds for uniform conditional error over all bit positions in external-length documents of unrestricted horizon. It does not preclude exact storage on one fixed finite horizon, since then the entire history is finite.

The actual control independently decoded the base and residual bytes via ctw_mdl.Model and residual_raw.unpack/Decoder in the shared workspace, verified canonical repack, then observed only the manufactured histories with k=7 and their common zero-bit continuation. The base snapshots were exactly equal; residual states were [0,1]; all eight common-phase base probabilities agreed. No corpus, historical replay, heldout body, alternative fit, or GPU measurement. This is an exact separation of one-bit learned recurrence from every fixed finite-suffix conditional model, not a claim that such histories are typical of language or that an observed paid compression gain establishes reasoning. A suffix model with a separately stored reset bit is recurrent and outside the excluded class.
## Prior art and attribution
The exact bounded-suffix notion is classical definiteness: M. Perles, M. O. Rabin, E. Shamir, *The Theory of Definite Automata*, IEEE Transactions on Electronic Computers EC-12(3), 233–243 (1963), https://doi.org/10.1109/PGEC.1963.263534 (authors' institutional record: https://cris.huji.ac.il/en/publications/the-theory-of-definite-automata/). Related exact regular-language suffix separation: W. Czerwiński, W. Martens, T. Masopust, *Efficient Separability of Regular Languages by Subsequences and Suffixes*, ICALP 2013, https://arxiv.org/abs/1303.0966. The finite product/subset graph tools are not asserted novel. The probability-row Chebyshev formulation and actual portable phase56 learned-head rational discrepancy are the relevant application; no priority claim.

