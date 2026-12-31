# Exact marginalized causal copy prediction needs history-scale state

This strengthens the earlier provider-interface history lower to the actual raw renewal law, without giving an observer latent segment boundaries. It concerns a fixed known identity-copy model, not learned parameter uncertainty, approximate prediction or the complexity of every architecture.

## Model and claim

Fix a finite alphabet of size A >= 3, designated symbol #, and K >= 1. At each segment boundary, choose literal with probability 1-g and output one symbol from a fixed strictly positive iid base B, or with probability g choose uniformly one nonempty contiguous interval of the already emitted history of length at most K and emit its exact spelling. Here 0 < g < 1 is fixed; before there is any available interval use the literal route. Pending segment probabilities are integrated in raw prefix conditionals. Each segment is finite and every finite raw history has positive probability via literal-only paths. The model may equivalently be stopped externally after a prescribed length; the conditional future queries below have sufficient horizon. No STOP is required for the infinite raw stream.

Write b=A-1, E=b^K, V=b^(K-1). Any deterministic exact causal predictor that can give every future raw cylinder probability (or, equivalently, all exact one-symbol probabilities and causal state updates) requires at least (E-V) log2 n - O(1) bits of retained history-dependent information at arbitrarily large lengths n, even with fixed parameters and free current length. Constants depend on K and A. Count all accessible past memory/replay or other history-dependent information, not just activation registers. A general state may store less only if its task is weaker (e.g. approximate law, limited query horizon, or external accessible history counted separately).

## Why a known boundary is available without observing segmentation

Take histories x over the b-symbol subalphabet excluding #, with fixed length n0 and fixed last K-1 symbols (empty suffix when K=1). Append # once to form h=x#. Until this final marker is emitted, no prior source interval contains #. Any latent copy segment launched before or at that output position cannot emit #. Thus under the exact posterior on segmentations conditioned on observed h, the last symbol was emitted by a literal segment and the endpoint is a segment boundary with probability one. This follows from identity copying and does not claim synchronization for arbitrary transformed channels.

## Distinguish different substring count profiles in raw law

Let C_t(w) count occurrences of a word w wholly inside the first t symbols. Compare two such histories h,h' of equal length t=n0+1, with equal final K-1 symbols. Suppose their substring counts differ for a word of length <=K. Choose the smallest differing length m and a word y of that length. Both histories are known boundaries. For the next raw prefix y of length m, the first future copy route may choose a source interval of length ell >= m. It emits y at its outset exactly when that interval's first m symbols are y. The number of eligible interval starts equals C_(t-ell+m)(y): the matching m-word ends at most t-ell+m. Thus the first-copy contribution to P(y|h) is
  (g/I_t) sum_(ell=m..K) C_(t-ell+m)(y),
where I_t=sum_(ell=1..K)(t-ell+1) for t>=K.

Removing the last ell-m possible ends subtracts only counts determined by the final ell-1<=K-1 symbols of h. These are identical for h'. Therefore each term has difference Δ C_t(y).

All other latent raw prefix explanations begin with a literal or a copy of length <m. In either case every copy in such an explanation contributes fewer than m observed symbols, possibly censored. Its complete/censored probability is determined by shorter substring counts, the common length, and suffix corrections of length <=K-1. After the same observed future prefix is appended to h,h', every shorter count increment is determined by the same suffix and appended symbols. Hence the contributions of these explanations (including any later copy crossing the queried horizon) are identical. The literal iid base is common. Consequently
  P(y|h)-P(y|h') = (g/I_t)(K-m+1) Δ C_t(y) != 0.
This proves distinct count profiles have distinct entire future conditional raw laws. It also applies to a positive base and boundary gate determined by a bounded suffix if the compared histories agree on every required suffix and the distinguished gate is positive; no claim for arbitrary adaptive bases/gates.

## Number of distinguishable histories

Use the directed de Bruijn graph over the b-symbol subalphabet. Vertices are words of length K-1 and directed edges are words of length K (including loops for K=1). Every word beginning and ending in a chosen vertex and tracing an Euler circuit realizes its edge-count vector as the K-word counts. The real circulation subspace has dimension E-V+1, because the graph is strongly connected and incidence rank V-1. Intersect with the zero-total hyperplane to obtain dimension r=E-V; the total functional is nonzero on a circulation (e.g. a loop). The subspace has an integer basis v_1,...,v_r spanning it over Q after clearing denominators.

For integer M, choose edge multiplicities
  c=M*1 + sum_i a_i v_i,
where all a_i independently range from 0 to floor(M/(2rC)) and C bounds absolute basis entries (if r=0 no lower needed). The all-ones vector is a circulation, every edge remains strictly positive, and total multiplicity ME is fixed. Every vector has an Euler circuit starting at one fixed vertex; this realizes a word of length ME+K-1 with fixed initial/final K-1 suffix. Different a vectors give different K-word counts. Appending # can only add K-word occurrences containing # determined by that fixed suffix, so the distinct count profiles survive. There are Ω(M^r)=Ω(n^r) histories of the same length n=ME+K after marker. By the preceding distinction theorem no two can share the same exact predictive state. Thus at least r log2 n-O(1) bits of retained history-dependent state are necessary. A common extra loop multiplicity can interpolate lengths if desired, but arbitrarily large common lengths already prove the lower.

This is an exact behavioral-memory lower even when latent boundaries are unobserved, for identity copying and known fixed positive base/gate. It is not a universal lower for all LMs, no bound on average compression cost, no lower on independent random samples or approximate TV/log-loss, and no fixed-width hardware timing claim. Classical Euler/de Bruijn count construction provides the combinatorial dimension; the raw-marginal distinction step is the substantive bridge to the causal copy observer.

## Finite-length strengthening in the practical sparse-count regime

The same raw-law distinction also gives a near-full-history lower without taking n astronomically large at fixed K. Assume K>=2, n0>=K. Among uniform independent b-symbol words x of length n0, the probability that two specified distinct length-(K-1) substrings agree is exactly b^(-(K-1)), even if they overlap: for start displacement d<K-1 the combined length K-1+d block has period d, imposing K-1 independent symbol equalities; for disjoint substrings the result is immediate. Union bound over all pairs gives bad fraction at most δ=binom(n0-K+2,2) b^(-(K-1)). If δ<1, at least (1-δ)b^n0 words have all their length-(K-1) substrings distinct. Their de Bruijn walk has no repeated vertices and its K-word edge multiset is a simple directed path, hence uniquely determines the original word (at least one edge). Pigeonhole over the b^(K-1) possible final suffixes gives at least (1-δ)b^(n0-K+1) such words with a single common suffix. Append the same fresh marker #. Distinct K-word count profiles survive, and by the proved exact raw-marginal distinction they require distinct causal predictor states. Thus the worst-case retained information at length n0+1 is at least
  (n0-K+1) log2 b + log2(1-δ) bits.

In the parameter regime K=16, A=256, n0=222998 this is approximately 1.7826 million bits, close to the raw word size, because δ is negligible. This is a mathematical all-history family with those numerical parameters, not an observed real document or a lower on typical English text. No new empirical sample, no approximation claim. Together with the circulation result this distinguishes sparse-history and fixed-K large-history regimes.

