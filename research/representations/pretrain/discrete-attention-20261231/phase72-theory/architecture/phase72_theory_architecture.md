# Phase 72: proper lexical grounding and neutral joint type refinement

This annex develops a mathematical and executable bridge from raw lexical evidence to learned opaque semantic operations. It is a **source-only theoretical and constructed-control result**, not a new natural-language fit, heldout result, or GPU benchmark.

## 1. Proper generative grounding

Let \(U\) be a lexical type and \(V\) an executable semantic operation. Parameters are a proper prior \(\pi_u\), a proper conditional transport \(C_{uv}\), a common stopped raw source \(B\), type-conditioned proper raw sources \(L_u\), and a source mixture weight \(0\le\lambda<1\). For a raw question \(q\) and an actual proper conditional answer law \(K_v(a\mid q)\), define
\[
P(q,a)=\sum_{u,v}\pi_u C_{uv}[(1-\lambda)B(q)+\lambda L_u(q)]K_v(a\mid q).
\]
The answer provider uses observed \(q\), not answer labels. Unavailable operations retain a declared proper ordinary fallback, not renormalization over successful operations. The common raw-source branch remains positive on declared support. If all typed likelihoods are zero or equal at a question, the semantic posterior is exactly the prior marginal \(\pi C\); there is no unseen-word correctness guarantee.

The reference typed question source is a proper concatenation of learned raw lexical gaps and shared opaque numeral spelling sources. Numeral sources generate raw sign/digit/point sequences without semantic values or operation-specific digit distributions. Lexical gaps have a common proper stopped background and type-conditioned learned nonempty raw word renewal. All block and word boundaries are marginalized. For prefix mass, count the first block whose cumulative emitted length reaches the nonempty observed prefix; earlier blocks end strictly before it, later blocks integrate to one. Empty gaps do not duplicate that event.

For complete frames with a common digit alphabet excluded from every gap alphabet, the next gap can end only at the first remaining digit or its immediately preceding valid optional sign. The final gap must consume the remainder without digits; mandatory numeral blocks require enough remaining digits. This exact support prune retains all compatible sign and numeric splits. Generic prefix/block convolution remains the fallback. Actual delimiter framing and ordinary base/source properness are explicit contracts, not consequences of a merely positive byte predictor.

The raw question marginal \(Z_q=\sum_u\pi_u[(1-\lambda)B(q)+\lambda L_u(q)]\) is independent of \(C\). Thus changes to \(C\) alone have **exactly the same joint and conditional-answer likelihood gain**. Changes to the lexical source can improve joint likelihood without improving conditional answer likelihood. Both are calculated separately; a code-matched independent transport (every \(C\) row equal) is a necessary semantic-grounding control.

CPT1 encodes the actual proper row laws via the shortest declared identity, independent, deterministic-map, dense or row-dictionary representation. GOP1 encodes the lexical prior, mixture and shared raw source plus CPT. The operation/base CP and source framing are separate charged inputs.

## 2. Neutral semantic-conditioned lexical birth

For an old lexical type \(u\) with semantic ticket row \(c\), choose integer allocation \(0\le d_v\le c_v\), with both parts nonempty. Clone the raw source \(L_u\), split its prior mass proportionally to the two row totals, and use normalized semantic rows \(d\) and \(c-d\). The sum of the new joint masses \(\pi'_u C'_{uv}L'_u(q)\) and \(\pi'_{u'}C'_{u'v}L'_{u'}(q)\) equals the old term pointwise. The same holds for the common base branch. The full raw law is identical.

The old posterior on \(U=u,V=v\) splits in ratio \(d_v/c_v\). Conditional on lexical type, question-mode and segmentation posterior depend on observed \(q\), not on \(v\). Therefore all-use lexical word/gate counts marked once by \((u,v)\) can be reused for every neutral birth; clone counts are weighted sums with coefficients \(d_v/c_v\), common spelling/background counts unchanged. This allows answer evidence to break lexical symmetry from one untyped lexical source, without known operation labels or repeated source-chart fitting for each birth. If the old semantic row has only one supported operation, this split cannot introduce an observable semantic distinction.

A complete-data specialization is a proposal. Compare the actual code-paid Jensen change relative to the neutral original law, not absolute complete scores across different latent lifts. Direct raw replay and conditional answer evaluation remain stronger tests. Exact finite CPT row search uses nonnegative rowwise likelihood bounds and a shared weighted AM–GM tangent bound, along with actual partial code lower bounds. Unvisited candidates under resource caps are unresolved.

## 3. Shared lexical edge semantics under weak path evidence

For a names-free observable descriptor \(x\), normalize the proper lexical source into \(\alpha_u(x)\) and define \(p_x(v)=\sum_u\alpha_u(x)C_{uv}\). Arbitrary overlapping descriptors or feature tuples are not separate emitted raw segments. Their source likelihood must not be multiplied into a purported raw story likelihood. This is a proper conditional answer model; a full joint raw source additionally requires genuine disjoint/reversible emissions or a marginalized source segmentation.

The ELG1 adapter uses a proper shared stochastic path closure. Absolute source-only path weights and missing-path/raw reserve mass retained. The existing LCE path DAG uses independent draws per use. Given its nonnegative derivative \(D_x(v)\) with respect to the semantic edge law, the exact lexical joint expected counts are
\[
R_x(u,v)=\alpha_u(x)C_{uv}D_x(v).
\]
Their sum \(n_x\) is the expected number of actual draws, not distinct descriptors. Typed source credit is analogous with the actual typed-mode posterior mass. For persistent physical edge labels, instead obtain full per-edge posterior \(r_e(v)\), then lift via \(D=r_e/p_x\) on positive support. If a path provider gives visited-indicator posterior \(k_e(v)\) and birth mass \(b_e\), the unused correction is \(r_e(v)=k_e(v)+(b_e-\sum_v k_e(v))p_x(v)\) only when unused labels do not affect likelihood/normalization and the source path choice is label-independent. Traversal multiplicities are not visit indicators.

For conditional semantics, the exact complete-data Jensen proposal includes
\[
\Delta Q_{\rm conditional}=\Delta Q_{\rm source\ numerator}-
       \sum_x n_x\log\!\frac{z_x({\rm new})}{z_x({\rm old})}.
\]
The denominator correction is essential. If the semantic readout is invariant to edge labels, descriptor compression cannot improve conditional answer likelihood. A raw source numerator can still improve; using it alone falsely claims semantic learning. For an actual joint generator emitting each disjoint descriptor once, the matching raw source factors cancel the conditional denominator, not otherwise. The neutral lexical split above preserves every edge semantic law pointwise and therefore any fixed proper path provider, so marked lexical counts reuse exactly. Direct conditional CPT optimization through the positive path circuit sums all uses and pays the actual code; repeated persistent draws need their actual joint factor model rather than the independent-per-use polynomial.

## 4. Neutral simultaneous lexical/semantic variation

An exact neutral decomposition of an old product \(P(x)c(v)\) into \(T\) proper product components with positive weights \(w_t\) requires the centered cross covariance to vanish:
\[
\sum_t w_t(P_t(x)-P(x))(c_t(v)-c(v))=0\quad\text{for all }x,v.
\]
Weighted centered source and semantic contrast subspaces are orthogonal in the \(\sqrt w\)-orthogonal space, hence
\[
\operatorname{rank}(\text{source contrasts})+
\operatorname{rank}(\text{semantic contrasts})\le T-1.
\]
This applies even to infinitely many raw strings, since the contrast space is finite-dimensional. A binary neutral split cannot vary both sides; at least three children are required for simultaneous rank-one source and semantic differences.

An executable source-neutral representation inserts an observable proper subtype row \(r_s(t)\) (finite raw observer terminal state \(s\)) and CPT \(C'\). The joint \(P(x)r_s(t)C'_{tv}\) is proper. Pointwise neutrality is certified by \(r_s C'=c\) for every actual observer row. The rows span dimension \(1+\operatorname{rank}(r_s-r_0)\); columns of \(C'-\mathbf1c\) lie in its nullspace, giving the bound without knowing the expected subtype prior. A three-child rank-one construction uses \(r_s=((1+f_s)/3,(1-f_s)/3,1/3)\), for an actual bounded observable contrast \(f_s\), and semantic rows \(c+g,c+g,c-2g\) with \(g\) a simplex-safe zero-sum contrast. Exact neutrality is independent of wording. FTO1/OFR1 encode finite raw observers and subtype transport; all source marginal masses remain unchanged after proper observer/CPT edits. Additional hidden contrasts do not by themselves establish semantic evidence or replace joint operation learning.

If an actual stopped lexical source has event-boundary probability \(s_0>0\) of STOP, and event word \(w\) maps observer state \(s\) to \(\delta_w(s)\), form the nonterminal matrix \(Q\). Its row sums are \(1-s_0\). The exact terminal subtype masses satisfy
\[
(I-Q)H=s_0 R .
\]
Conditioned on a subtype \(t\) with positive \(H[s,t]\), the proper latent-first STOP weight is \(s_0R_{st}/H_{st}\), and event weight \(p(w)H_{\delta_w(s),t}/H_{st}\). Telescoping yields exactly \(P(x)r_{\mathrm{end}(x)}(t)/H[0,t]\); a.s. STOP follows from conditioning a proper finite-string law on a positive terminal event. For an arbitrary common raw base, its actual terminal expectation is separately required; otherwise use the proper observed-source factorization, not a fictitious latent-first normalizer.

## 5. Constructed controls and limitations

All controls source-only, exact rational arithmetic, no natural corpus or heldout.

- Invented opaque numeral source using the actual Phase69 model/provider source: ambiguous sign had two positive segmentations; exact prefix law. Complete digit prune reduced 16 to 7 block cells and 11 to 4 gap records on a constructed 12-byte string, same probability and credits.
- GOP1 one-type model 99 B; neutral split and fitted model 104 B. Marked credit reuse exactly equals full neutral replay. One fixed-shape joint fit changes two lexical rows, raw likelihood ratio ≈422.13 and conditional answer ratio ≈2.525; insufficient to pay 5 B, both offered paid births rejected. CPT finite menu exact vs direct replay, 11 search nodes/5 leaves/4 prunes.
- ELG1 four constructed path records: persistent model 111 B, temporary derived LCE bank 38 B; exact expected independent edge draws \(49/13\) versus brute path reference. Neutral semantic split exact law and marked counts, paid births rejected. Direct path CPT circuit 38 nodes, 10 search nodes/6 leaves/1 prune, exact comparison. Invariant semantic readout: naive descriptor Q strictly positive, corrected conditional Q strictly negative, same actual answer law.
- OFR1 simultaneous rank certificate \((1,1,2)\), model 111→151 B, unchanged raw and path law, paid Jensen negative. Exact terminal prior \((14/57,8/19,1/3)\) and conditional word mass verified.

These demonstrate exact mechanisms and actual finite code prices, not natural transfer, efficient large-scale pretraining, arbitrary architecture optimality or GPU throughput. Source caches, derived path banks, compilation, exact arithmetic and temporary memory remain costs. Exact factor/path computation can be exponential. Strong natural evidence requires separately prospective raw source and semantic comparison with matched full budgets.

## 6. Reproduction

The source files are phase72_common.py, phase72_renewal.py, phase72_circuit.py, phase72_path_core.py, phase72_grounding_source.py, phase72_grounding_transport.py, phase72_grounding_cpt_search.py, phase72_edge_grounding.py and phase72_edge_refinement.py. The first four contain only needed exact arithmetic/renewal/path support. Run phase72_grounding_digit_check.py, phase72_edge_grounding_check.py and phase72_edge_refinement_check.py with these modules in the same Python search path. phase72_grounding_check.py also uses the prior Phase69 dm_math_phase69_model/schema/polynomial/lexical source modules for an actual source ABI check; it creates an invented model, not a trained checkpoint or dataset. No other data required.
