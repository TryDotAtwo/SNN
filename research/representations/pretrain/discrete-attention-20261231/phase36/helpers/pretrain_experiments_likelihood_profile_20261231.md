# Exact likelihood profile for a shared operation with a physical-code oracle

This solves one obstacle from previous robust operation birth: an exact free-decision master may generate positive reduced-price columns whose *actual* raw marginal likelihood is unacceptable. We require a global feasibility certificate over an entire offered operation family, separate from already-selected decision duals. Conditional gradients are classical: Martin Jaggi, "Revisiting Frank-Wolfe: Projection-Free Sparse Convex Optimization", ICML 2013 (https://proceedings.mlr.press/v28/jaggi13.html). The new contribution here is the exact rational likelihood/physical-map interface and family exclusion, not Frank-Wolfe itself.

## 1. Positive affine target-law domain

For observed causal contexts i=1,...,m with positive integer multiplicity n_i, fixed target y_i only used in fitting/evaluation, and fixed base law, operation-independent normalizer and remaining parameters, let f be a deterministic shared output operation in declared legal code family K, not an arbitrary label-conditioned action. Write the actual target probability as

`p_i(f)=b_i + Σ_v a_{iv} 1[f(v)=y_i]`,

with b_i>0, a_{iv}≥0 and total≤1. The finite observed source support includes only causal runtime values. Every legal operation has physical code no more than B bytes; for an identity-default literal map actual VM1 code enforces this exactly. Let K' be all these per-observation probability vectors (including identity if it relaxes a required nonempty operation code) and C=conv(K'). Finite wire code implies finite K'. For any p∈C, all p_i≥b_i>0. The mixture p is a mathematical relaxation: it is NOT an accepted or deployable checkpoint. If proper laws have endogenous hidden state or varying normalization under f, this affine contract need not hold; do not silently apply it there.

Let N=Σ n_i, L(p)=Σ n_i log p_i, and positive immutable reference r_i. Nondegrade requires product ∏ p_i^{n_i}≥∏ r_i^{n_i}.

## 2. Exact whole-family upper at any positive anchor

For a positive rational anchor p, define the exact linear oracle

`U(p) = max_{q∈K'} Σ_i n_i q_i/p_i.`

Its constant is Σ n_i b_i/p_i; per input literal v, each complete raw stop event y has signed coefficient Σ_{i:y_i=y} n_i a_{iv}/p_i. Therefore architecture's VM1 optimization over the true self-delimiting shared-prefix map byte budget supplies the exact max and one actual legal q. This is generic to any family with an exact linear optimizer of the target vector.

For every q∈C, the weighted arithmetic-geometric mean inequality gives

`∏ q_i^{n_i} ≤ ∏ p_i^{n_i} [U(p)/N]^N.`

Proof: apply ordinary AM-GM to n_i copies of q_i/p_i. The linear maximum over C equals that over K'. Therefore if

`sign( ∏ (p_i/r_i)^{n_i} [U(p)/N]^N − 1 ) < 0,`

*every* legal map of the offered family violates the required likelihood floor. No approximate log arithmetic, no selected-column screen, no enumeration of maps. Strictness matters: equality does not reject. The certificate remains valid for any externally certified upper U≥U(p), even if the oracle did not find its maximizer. If p∈C, then U(p)≥N (the weighted sum at p equals N), useful sanity. Separately, the pointwise independent-target oracle replaces each p_i(f) by b_i+Σ a_{iv}, ignoring consistency and price. Its negative exact sign is a cheaper family no-go.

For VM1 specifically, retaining changed v→y requires at least the exact singleton code length 4+2|v|+len(varint(|y|))+|y|. The node path, edge bytes and output literal persist under every supermap; increasing branch count cannot reduce varuint length. Remove all v≠y whose singleton lower bound exceeds B from the coefficient list before computing even the pointwise ideal. Identity v=y is not an override and must remain. This yields a strict *actual permitted code* relaxation, not an arbitrary output length filter.

### Outward rational oracle
For positive terms c=n_i a_{iv}/p_i and constant n_i b_i/p_i, choose integer scale S and replace each with ceil(S c). Aggregate exactly integer VM1 rewards. For every map, original scaled reward ≤ rounded reward; hence U=best rounded total/S is rigorous. The implementation derives initial greatest power-of-two S fitting a conservative positive signed64-ledger total; arbitrary Python integers are the no-overflow fallback. No empirical probability invented. The selected map itself may be suboptimal for true rational coefficients, so its actual q is reconstructed exactly. Its directional derivative lower bound g=Σ floor(S n_i(q_i/p_i−1))/S remains true, including negative terms. Refine S only if unresolved and caller pays the remaining oracle cost. Exact Fraction oracle is the reference.

## 3. Certified relaxed improvement and convergence

For any q with true directional derivative g* =Σ n_i (q_i−p_i)/p_i>0, along p(t)=(1−t)p+tq:

`L'(0)=g*,  −L''(t)=Σ n_i(q_i−p_i)^2/p_i(t)^2.`

Let C≥Σ n_i(q_i−p_i)^2/min(p_i,q_i)^2 and g≤g* with g>0. Then for 0<t≤min(1,g/C), Taylor with integral remainder gives L(p(t))−L(p)≥t g−t² C/2≥t g/2>0. Use the largest dyadic power not exceeding that proven limit, and exact factor check of actual gain. Our C is sum of exact integer ceilings to avoid constructing a common enormous denominator. Positivity is preserved by convex combination.

With exact LMO and finite K', positive uniform row floors provide finite uniform C. If the exact conditional-gradient gap G=U(p)−N stays≥δ>0 infinitely often, each corresponding largest-dyadic step has a uniform positive gain, contradicting finite maximum L. Thus the exact-gap subsequence tends to zero; the traditional concave tangent bounds L*−L(p)≤G, and the product bound improves it to N log(1+G/N)≤G. In particular if the global relaxed optimum is strictly below reference, unlimited exact conditional gradients eventually give a strict family exclusion. The bounded approximate implementation reports unresolved rather than claiming convergence. If relaxed optimum exceeds reference, at least a mixture can pass; a deterministic legal map need not. For the control two rows with same source literal a and mutually exclusive targets x,y, b=1/8,a=3/4, reference each3/8, individual legal map probabilities (7/8,1/8) or reverse are worse while the 1/2 mixture (1/2,1/2) passes. Never turn a relaxation into a claimed model.

## 4. A stronger common master cut (proof only)

At any positive anchor p, write R=∏(r_i/p_i)^{n_i}. If a prospective q passes NLL, then by AM-GM necessarily Σ_i n_i q_i/p_i≥ N R^{1/N}. Choose any positive rational τ with τ^N≤R, checked by the same exact signed-factor product comparator. Then a valid global affine cut is

`Σ_i n_i q_i/p_i ≥ N τ.`

An outward dyadic lower bound τ can be refined only as needed for actual separation. For fixed affine normalization, this cut applies to every new operator column, rather than one old dual or one sampled map. It is a necessary constraint, not sufficient NLL and not affine if denominator depends on the new operation. Multiple anchors may strengthen a decision master, but may not be needed if the direct family oracle already has strict negative sign.

## 5. Verification and costs

`likelihood_profile.py` source note `pretrain_experiments_likelihood_profile_20261231.py`. Exact finite controls: 20 exact LMO vs exhaustive legal maps at actual wire caps, 568 exact product-bound checks, 12 certified short steps, 60 solver statuses independently checked against all maps, 1 explicit relaxation-not-checkpoint example. All passed. Independent critic PASS core math/code. The code accepts a positive-factor comparator `cmp` returning exactly -1,0,+1 (never an unresolved None). Actual full work includes target law, legal cap prefilter, aggregation, VM1 DP, exact comparator, anchor update and complete output acceptance. Deadline admission only between atomic operations; actual full wall is reported. No GPU or large-model claim.
