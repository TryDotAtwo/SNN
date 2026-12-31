# Finite support, exact completion and resource bounds for learned normalized latent operations

2026-12-31. Source-only mathematical result; no new corpus, test, fit, or numerical control. It concerns the complete-data conditional auxiliary of any finite tied log-linear operation, including causal relevance among eligible donor intervals. It is not a guarantee about the marginal raw likelihood or about a fixed additive ticket format.

## 1. General setting and what the evidence means

At each old-posterior launch type or occurrence i, let the finite eligible alternatives a have fixed base exposure h_{ia}>0, fixed real feature vector f_{ia} in R^d and old expected counts c_{ia}>=0. Only i with r_i=sum_a c_{ia}>0 matter. Base exposure can be causal multiplicity of fully available donor intervals. All strictly compatible complete and censored events must be included in the posterior generating c; no future information in h or features. An old latent posterior need not be normalized per i, and r_i need not be one. This proof works for arbitrary nonnegative real expected counts.

For a new shared log-parameter x, set
  p_{ia}(x) = h_{ia} exp(f_{ia}·x) / sum_b h_{ib} exp(f_{ib}·x),
  Q(x) = sum_{i,a} c_{ia} ln p_{ia}(x).
Zero-c terms are omitted. Constants h may encode multiplicity; if using individual donor identities and tied group weights, aggregating expected counts to group and replacing ln p_individual by ln p_group changes only a fixed additive constant. Q is concave, finite, nonpositive. As an all-use expected log gain, Q(x')-Q(x) is the usual Jensen lower bound on marginal raw log likelihood gain for a fixed augmented latent law; add the actual serialized parameter, program and metadata fee separately. This is not a marginal upper bound.

The strict-positive finite support is fixed during this M-step. Arbitrary new representations/operations may change support, features, tied parameters and availability. Those changes require the model's proper generative construction and actual raw replay, rather than extrapolation from this auxiliary. In particular a coarse renewal-arc augmentation sums donor choices BEFORE taking ln; that different Q need not be concave in these log parameters, even though its Jensen certificate is valid and may be stronger.

## 2. Exact recession cone and finite attainment

Define the cone
  C = {v: (f_{ia}-f_{ib})·v >= 0 for every i, a with c_{ia}>0, b eligible}.
Define the constancy vector space
  G = {v: (f_{ia}-f_{ib})·v = 0 for every i, a,b eligible}.
The lineality of C is G: every active i has at least one positive-c alternative, so equality of all listed comparisons gives equality for all pairs. Shifting x along G leaves all conditional p unchanged.

**Theorem.** Q has a finite maximizer iff C=G. In that case its maximizer is unique modulo G. Otherwise a whole nontrivial cone of directions increases Q toward a strictly larger limit.

Proof. For a positive-c a, the negative log probability along x+t v is
  -ln p_{ia}(x+t v)=ln[sum_b (h_{ib}/h_{ia}) exp((f_{ib}-f_{ia})·(x+t v))].
If v in C, all summands are nonincreasing in t; if v not in G, some summand in a positive-count term strictly decreases, hence Q strictly increases for all finite t. Thus C strictly larger than G excludes finite attainment.

For sufficiency, a level Q(x)>=Q_ref for any finite feasible reference implies each c_{ia} ln p_{ia}(x)>=Q_ref, since every such term is nonpositive. The individual denominator term b gives the explicit linear inequalities
  (f_{ib}-f_{ia})·x <= ln(h_{ia}/h_{ib}) - Q_ref/c_{ia}.                  (1)
The recession cone of this finite polyhedron is exactly C (check all homogeneous inequalities). If C=G, intersect with G-perp: the polyhedron is bounded, because a normalized unbounded sequence would have a nonzero limit direction in C intersect G-perp. It is closed. The Q level set there is nonempty and compact, so continuity attains the maximum. Strict concavity modulo G follows from its Hessian
  -sum_i r_i Cov_{p_i(x)}(f_{ia}),
whose nullspace is exactly G for any finite x (all eligible p_i strictly positive).

This supplies a resource-valid finite log-parameter bounding polytope in the identifiable quotient, not an invented grid cutoff. For rational h,c and rational/polyhedral feature encoding, outward certified logs in (1) give a rational relaxation, and rational linear optimization bounds any desired linear contrast. A declared actual code budget can tighten it. A maximum over rational/integer/dyadic wire parameters is a separate finite search; the real optimum need not be rational. If the model fixes lower/upper tickets or ties more than f describes, the real free-parameter optimum is only a relaxation.

## 3. Exact completion of unattained optima

Choose v in the relative interior of C, equivalently choose it strict on EVERY comparison where a strict inequality is feasible in C. The latter can be done by summing a finite set of feasible witnesses, one for each potentially strict comparison; rational LP suffices for rational features (homogeneity permits unit slack for the strict target). No probabilistic prior or sample threshold is required. All positive-c alternatives at one i have the same v-score, equal to the maximum. Let E_i be those eligible alternatives attaining that maximum.

Let Q_E denote the same likelihood with denominators restricted to E_i. It is at least Q pointwise and has exactly the original positive-c terms. For each x,
  lim_{t→∞} Q(x+t v)=Q_E(x).
The reduced Q_E has a finite maximizer modulo its own constancy space: if w were a nonconstant recession direction on the retained comparisons, choose a sufficiently large finite L. Then L v+w satisfies every original comparison (strict discarded comparison dominates finite w; retained has v-comparison zero), and is strict on some retained comparison. This contradicts the choice of v. Apply Section 2 to Q_E. Therefore
  sup_x Q(x) = max_x Q_E(x).
Outside E_i only temporary limit probabilities vanish. Do not silently replace the original proper positive model by this observation-dependent truncated law, and do not assert those alternatives absent on new histories.

Explicit finite approximation: for any finite x, write A_i = (sum outside E_i h_{ib} exp(f_{ib}·x))/(sum inside E_i h_{ib} exp(f_{ib}·x)); let delta_i>0 be the minimum v-score gap to a discarded b. Then
  0 <= Q_E(x)-Q(x+t v) <= sum_i r_i ln(1+A_i exp(-t delta_i))
                            <= sum_i r_i A_i exp(-t delta_i).
The inequality holds even before optimization of x; the term is zero for unchanged rows. This gives a justified tradeoff between precision/scale and auxiliary regret. When f and x are integer exponents and scores are powers of 2, use log base 2 with the same cone; an integer v is available after rational LP/denominator clearing, and the final gap bound is sum r_i A_i 2^{-t delta_i}/ln 2. Each A_i is then rational, usable with directed logs and actual code widths. For an operator with arbitrary rational positive cell weights, use directly integer-scale rays as below. No guarantee that extra precision pays the actual fee; compare actual candidates or certified upper/lower limits on the declared objective.

## 4. Direct graph criterion for full donor row weights

For a fixed query class and freely adjustable positive group weights lambda_b, use f_{ib}=onehot(b) with x_b=ln lambda_b. Make a directed graph on groups appearing in active exposures. Arc a→b iff some i has c_{ia}>0 and h_{ib}>0. Weak components equal exposure coavailability components (positive-count a connects all alternatives at i). The cone is all assignments v with v_a>=v_b on edges. The constancy space requires equality along all edges. Thus finite attainment is equivalent to each weak component being strongly connected. Gauge freedom is one multiplicative scale per weak component. Strong connectivity can be computed on a bipartite event-level graph (group→i if c_{ia}>0; i→group if h_{ib}>0), without materializing all pairs. Groups with no active exposure are unconstrained.

Within an SCC, directed path addition of (1) gives explicit finite differences between log group weights for any Q>=Q_ref. If a strong component has an outgoing edge to another, no finite unrestricted optimum. Every i's positive-count groups mutually reach and hence belong to one SCC S_i. Retain at i exactly the exposed groups in S_i. This reproduces E_i by taking integer levels lev(S) decreasing strictly on the SCC DAG edges. The reduced Q separates by original SCC, and each restricted active component satisfies the finite-attainment criterion. A group with no surviving opportunity contributes no term. For within-SCC positive rational weights lambda'_b, scale them by lambda_b=T^{lev(S_b)} lambda'_b, with integer T>=1 and nonnegative levels. Clear denominators globally or per weak component if appropriate to the wire. Then
  Q_E-Q <= sum_i r_i A_i/T,
because every discarded SCC has at least unit level gap. A_i is the exact ratio of discarded to retained weighted exposure before scaling. This directly gives a finite sufficient T and an actual byte-price comparison, without arbitrary ticket maxima.

Independent rescaling of disconnected exposure components need only preserve the observed auxiliary's conditional law. It need not preserve future raw predictions where groups co-occur. By contrast one common scaling of a whole query row preserves the row normalization for every history (when the declared kernel allows that physical representation). Do not use finite-FIT SCC gauge to delete persistent structure without a future-equivalence proof or a newly priced candidate.

## 5. Interpretation, useful decision and key limitation

This is the finite conditional exponential-family direction-of-recession theorem specialized to all-use latent operation selection, with an explicit support graph, cohort-dependent exposure, and code-scale regret. It is not presented as a new theorem about exponential families in general. Useful primary sources: L. R. Ford Jr., "Solution of a Ranking Problem from Binary Comparisons", American Mathematical Monthly 64 (1957), DOI https://doi.org/10.1080/00029890.1957.11989117 (binary comparison connectivity). C. J. Geyer, "Likelihood Inference in Exponential Families and Directions of Recession", Electronic Journal of Statistics 3 (2009), https://arxiv.org/abs/0901.0455 (general directions/completion; self-contained proof above). H. L. Turner et al., "Modelling rankings in R: the PlackettLuce package", Computational Statistics, DOI https://doi.org/10.1007/s00180-020-00959-3 (practical strongly connected choice networks and pseudo-observations). Here no invented pseudo-counts: use observed exact posterior support, explicit code regularization, or certified uncertainty.

On actual causal learning, count edges only where a positive posterior contribution is certified. Unknown/interval-zero entries do not justify a finite support/recession claim; can compute definite and possible graphs, or use exact necessary checks where decision-changing. A known positive old law plus exact match index may establish the support without evaluating enormous rational posterior magnitudes. For example, including positive literal reserve at every byte makes every causal renewal boundary reachable and future continuation positive; a donor identity has positive posterior iff it can match a complete or strict censored arc. No position-specific sample-dependent gate can be presumed from this.

Even with a strongly connected graph, no claim that data identify the latent donor semantics. Example: every eligible donor emits exactly the same raw word; all positive weights induce identical raw law but the complete donor-identity posterior objective has a strictly concave optimum at its old weights. Auxiliary curvature, exact hidden support and parameter identification are not evidence of raw/population identification. Exact raw paid replay and independent transfer remain necessary. This diagnostic is useful only if it avoids unnecessary unbounded/discrete scale search or makes a supported architecture proposal; another special format by itself does not advance expressive reasoning.

## Practical compact support certificate under causal persistent donors

When literal reserve is strictly positive at every raw byte and K>=1 with all earlier donor starts retained, an old complete/strict renewal match has positive posterior exactly when its causal matching count is positive (for a positive COPY gate and donor weights). One can therefore construct the exact graph in Section 4 from match support and causal availability without evaluating or rounding posterior magnitudes. This does not apply to unavailable emitters, zero gates or finite windows without their additional support rules.

Within one document, donor-group eligibility is nested: b is eligible at onset i iff its first donor start p_b<i. For a fixed query group, let t_a be the latest onset where any donor from group a matches the observed complete or strict arc. Then on this document the outgoing neighbors of a are exactly the groups with p_b<t_a. Sort groups by first start, retaining one vertex per eligible group and a chain of auxiliary vertices j, with j→j-1 and j→group_j. For each a with a match, add a→chain_rank(t_a), where the rank includes exactly the births strictly before t_a. Reachability between the original group vertices is the same as in the full comparison graph. For multiple documents, use separate auxiliary chains sharing the group vertices. This reduces named graph records to the number of group/chain vertices and matched group incidences after aggregating latest onset, rather than all eligible pairs at each occurrence. An interval-limited history can instead use the general bipartite graph. Availability and support are proved from actual legal causal counts, not inferred from a finite-width posterior endpoint.
