# Learned causal position state with exact shared occurrence attention: reversible endpoint transport and its limit

2026-12-31. Source-only proof; no raw corpus, test, fitted parameters or new controls. Distinct from fixed suffix-context concatenation and from claiming all causal key architectures permit a small suffix index.

## 1. Model and exact endpoint transport

Let an arbitrary finite deterministic causal state update s_{j+1}=δ_{x_j}(s_j) consume *every* visible raw byte, independent of which latent emitter authored it. A query state or additional causal query context q_i is available before launch i. A donor start p<i has key s_p. An allowed interval length l obeys 1<=l<=K and p+l<=i, with positive relevance W(q_i,s_p) (or any nonnegative ticket with an independent positive reserve). W can be asymmetric, a learned table or a general shared exact function. All legal source positions/lengths are included in the normalizer.

Write δ_u for the deterministic composite transition for a nonempty observed string u. A donor occurrence of u of length r, exclusive endpoint e, satisfies p=e-r and s_e=δ_u(s_p). When all δ_y are permutations of S, δ_u is invertible, and
  W(q_i,s_p)=W(q_i,δ_u^{-1}(s_e)).
Thus exact shared occurrence/endpos counts stratified by endpoint state s_e transport an arbitrary learned donor state from the start to the end, with no additional per-length donor tags. The string-specific inverse uses the actual observed u, not the representative longest string of a suffix-automaton state. Distinct lengths in one endpos class still have different δ_u, but their endpoint histograms are shared.

More generally, for fixed u,q a pointwise endpoint-only weight function exists on **all reachable possible start states** iff
  δ_u(a)=δ_u(b) implies W(q,a)=W(q,b).
Necessity compares the two possible starts given the same string/end-state. Sufficiency defines the transported weight at each image state by any preimage representative; states outside the image carry zero occurrence count. This condition is for a uniform local per-occurrence summary contract, not a universal memory lower bound or an iff for one fixed corpus where some starts never occur. If eligible histories/queries are further restricted, condition only the actually allowed joint start/query cases.

If every q in a declared finite query domain and all strings of length at most K are to be supported, the sufficient/necessary uniform condition is decidable without enumerating strings or the transition monoid. In the product graph on S×S, edges (a,b)→(δ_y(a),δ_y(b)), determine which pairs can reach the diagonal within K positive transitions. Compare the complete W column vectors on every such distinct reachable pair. Unbounded length uses ordinary reverse reachability. All deterministic state transitions are actual learned values; no probabilistic approximation. This includes noninvertible transitions when the lost start distinction never changes a donor weight.

## 2. Exact complete and pending-censor law

For a fixed u of length r and terminal state t, let C_t(m) count occurrences with exclusive endpoint e<=m and s_e=t; E_t(m) sum their endpoint positions. At launch i, all completed donor occurrences for length r have endpoints e<=i. Longer allowed intervals with this same observed prefix contribute, per occurrence, min(K-r+1,i-e+1) possible selected lengths including r. Set f=max(0,i-K+r). The total complete-plus-pending count in stratum t is exactly

  F_t = (K-r+1) C_t(f) + (i+1)(C_t(i)-C_t(f)) - (E_t(i)-E_t(f)).
  M_complete(q,u) = sum_t transported_W(q,u,t) C_t(i),
  M_strict(q,u)   = sum_t transported_W(q,u,t) (F_t-C_t(i)).

The formula treats a donor interval that ends exactly at launch as legal; larger positive interval cannot cross into unobserved source, so each strict extra length is counted once. It also works for any nonreversible state satisfying Section 1's fiber condition. As before, actual raw observation may be strictly censored at any read cut and all pending mass must survive.

The denominator at i is independent of u:
  Z_i=sum_{p<i} W(q_i,s_p) min(K,i-p).
It can use causal per-start-state counts and sums split at p<=i-K. At BOS/no eligible donor, use the declared literal law. Endpos transport changes representation, not selection probabilities. All latent COPY pending states retain their original q_i, i and normalized launch coefficient. A query may use full present causal state, not update the old selection denominator after observing more bytes.

## 3. Shared suffix index and resource scope

Standard suffix automaton (SAM) states collect substring endpos sets; use Euler occurrence markers tagged with the causal state at the endpoint. The same endpos set and per-tag endpoint moments are valid across all substring lengths in that SAM state, independent of the transformation δ_u. Historical snapshots at m and f must still exclude future endpoints, including clones created after the queried cut. The previously verified dynamic Euler clone-wrapping / persistent snapshots or exact recent-tail subtraction construction applies independently to each nonnegative endpoint-tag moment.

A dense realization uses O(|S| times index-size) named counters; a sparse or direct marker scan may be substantially better when few endpoint tags occur, but worst-case memory/speed advantage is NOT implied. Use actual live tag histograms, transition representation and query work to select between shared endpoint transport, fixed left-extension index if a suffix key has that structure, or unrestricted causal donor-index scan. The transition products/inverses, their caches and the actual state-record widths are persistent/working costs to count. This is not a claim that arbitrary noninvertible key logic admits small occurrence moments, nor that dense tags are preferable to explicit source positions in all regimes.

The state can encode learned finite positional groups rather than a fixed preceding byte: a scalar cyclic position, a finite product with learned byte-triggered permutations, or any finite permutation action. These are examples, not the conclusion; exactness is Section 1's fiber condition. A candidate transition edit changes the causal states of all later positions; fit its parameters, structure and model cost with a full valid raw evaluation, not a stale posterior table. Latent-dependent state update is outside the proof: if the hidden path also changes state, the joint posterior over its state/history must be retained or proved quotient-equivalent.

## 4. Intrinsic finite reversibility boundary

Suppose a finite mutable state machine is needed to reproduce a given deterministic causal output behavior on all raw strings. Its minimal reachable Moore machine is obtained by the usual output plus all-future-output equivalence (finite Myhill–Nerode quotient). A finite reversible (every input transition a permutation) realization exists iff the transitions of that minimal behavior machine are permutations.

Proof: in a finite reversible realization its reachable subspace from BOS is closed under each generator and its inverse, since the inverse is a positive power of the generator. The all-future-output equivalence is invariant under each forward generator and hence its inverse power. The induced maps on equivalence classes are bijective, so the minimal output behavior machine has permutation transitions. Conversely that minimal machine itself is a finite reversible realization when those maps are bijective. This concerns exact all-input behavior and finite state; a finite horizon or extra history/growing memory can admit other lifts.

For example a nontrivial last-symbol reset state is not a finite reversible output behavior (it erases the prior state and the minimal transition has rank one), despite being efficiently handled by fixed suffix extension. A reversible position-state architecture is not universally expressive by itself. Endpoint weighting may remain recoverable even when internal state is not reversible if the weight projection satisfies the fiber condition; otherwise the fallback is necessary.

## 5. Relation to research

This theorem gives a native structural reason to co-learn the positional transition representation and its operation/readout kernel: the same raw learned functional law may have an endpoint transport implementation for one representation and need more memory for another, yet wire/quality and actual computational cost determine the switch. No fixed Transformer, attention matrix format, arbitrary state alphabet or numeric width assumed. Classical ingredients are deterministic automata minimization and suffix automata endpos equivalence (Blumer et al., "The smallest automaton recognizing the subwords of a text", Theoretical Computer Science 40, 1985, https://doi.org/10.1016/0304-3975(85)90157-4). The new combination is the exact donor-relevance transport and complete/pending interval law under a learnable causal functional state. No natural corpus evidence or speedup measured here.
