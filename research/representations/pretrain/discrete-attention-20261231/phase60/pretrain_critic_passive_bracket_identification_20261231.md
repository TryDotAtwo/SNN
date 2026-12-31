# Passive average laws do not in general identify compositional operations

Source-only independent argument, 31 Dec 2026. This concerns the team's proper bottom-up stochastic bilinear word chart with a fixed externally specified distribution over splits. No GraphLog checkpoint, corpus or heldout is used. It is a different obstruction from inability to represent a nonassociative average by a finite associative algebra. Classical latent parse-tree identifiability problem: Hsu, Kakade and Liang, *Identifiability and Unmixing of Latent Parse Trees*, NeurIPS 2012, https://arxiv.org/abs/1206.3137 and https://papers.neurips.cc/paper_files/paper/2012/hash/50c3d7614917b24303ee6a220679dab3-Abstract.html . They study unsupervised generative latent parse models with varying hidden topology. Here even the complete labelled **conditional root distribution for every possible word** is observed; the following exact affine characterization and strictly positive counterexample use a different, more informative observation contract.

## 1. Exact compatible-operation polytope

Let d>=2 finite public states; leaves are known categorical vectors x_a. Let B be a proper stochastic bilinear product: each B(e_i,e_j) is a categorical d-vector, so its d^2 rows form a column-output stochastic map. Child draws are independent given the chosen split, and each child is independently drawn from the same specified conditional subtree law. For a nonempty word w, define P(a)=x_a and
P(w) = B(C_w),  C_w = sum_{w=uv} lambda_{w,u,v} P(u) tensor P(v)
where the nonnegative proper split weights are fixed, input-only, and known; uniform ordered full binary brackets have lambda=Cat(|u|-1)Cat(|v|-1)/Cat(|w|-1). Every split uses strictly shorter nonempty children.

Given the exact full P(w) for a substring-closed observed domain (or every nonempty word), **the set of all proper B that produce precisely these observations is exactly**
{ B>=0, row sums 1, B(C_w)=P(w) for each |w|>=2 }.
Necessity by recurrence; sufficiency by strong length induction. This is not just a Jacobian or local approximation: the globally compatible set is an affine slice of a product of simplices. If only selected long-word outputs were observed and some child words are not observed, the same claimed linear sufficiency does NOT hold.

Every actual compatible observation is a finite-rank constraint. In the infinite-word case a finite subfamily spans the C_w (dimension r<=d^2), and its constraints imply all the others, provided they belong to one consistent law. Existence of a finite basis does not supply a computable universal maximum word length, nor prove a finite search has exhausted the infinite span. For an actual observed finite closed domain, rational elimination/LP exactly answers compatibility and uniqueness.

At an interior B (all entries strictly positive), uniqueness holds iff r=d^2. If r<d^2, let nonzero h annihilate the entire span of C_w and choose output direction v=e_i-e_j. B' rows B'_p=B_p+epsilon h_p v are proper for sufficiently small nonzero epsilon and preserve all observed P exactly, globally. Conversely full rank forces equality of all rows. On a boundary, positivity inequalities may force uniqueness despite deficient rank; the actual polytope, not a rank heuristic alone, is authority.

## 2. Positive, full-rank, content-sensitive all-word ambiguity

Use d=3 public states, two distinct letters a,b with x_a=e_0, x_b=e_1. Let t=(1,-1,0) and
B0(e_i,e_j)=(3/8+(t_i+2t_j)/32, 3/8-(t_i+2t_j)/32, 1/4).
Let v=(1,-1,0), phi(x)=x_2, and
B1(e_i,e_j)=B0(e_i,e_j)+(1/16)(1[i=2]-1[j=2])v.
Every entry of both tensors is >=7/32 (third coordinate 1/4); row sums are exactly one. The average law is not constant across raw words: P0(ab) differs from P0(ba). The observed word vectors span R^3 since e_0,e_1 and P0(aa) are independent.

For either operation the third coordinate at every internal node is exactly 1/4, while every leaf has third coordinate zero. Thus phi(P0(u)) depends only on |u|. With Catalan (or any length-reflection symmetric) split weights, when the shorter averaged child laws coincide, the difference between B1 and B0 at word w of length n is
(1/16) v sum_{i=1}^{n-1} lambda_i [phi(P0(w[:i]))-phi(P0(w[i:]))] = 0,
because lambda_i=lambda_{n-i}. Induction proves identical full root distribution for **every** binary word, arbitrarily long, not merely finite TRAIN. Equivalently h_{ij}=1[i=2]-1[j=2] is a nonzero annihilator of every C_w. Yet on the fixed bracket ((aa)a), the inner law is identical and phi=1/4, so the outer law differs by v/64, TV exactly 1/64. Reversed bracketing has the opposite difference. This is not an invertible hidden-state relabelling artifact: public states and full root outputs are fixed, the labelled bracket-conditioned laws disagree, and the observed vectors span the whole ambient space. Nor is the ambiguity caused by zero row entries.

Consequently no amount of endpoint supervision under this same passive symmetric bracket averaging, nor a stricter loss, code price, or more accurate chart, can in general recover the actual bracket operation. Code priors may prefer one indistinguishable model; that is a selection principle, not empirical identification. This does NOT preclude learning the passive predictive law itself, or a stronger model with other observations. No claim that the actual GraphLog learned bank has exactly this ambiguity.

## 3. Repair: observable root-split interventions and minimum-cost basis

Suppose some fixed externally available probe can specify a root split into u,v while using the unchanged independently averaged internal child laws, and observe the full root categorical vector. This gives the exact affine equation B(P(u) tensor P(v))=p_probe. It does not need the child latent parses. If observed child words span R^d, choose d actual basis words; all d^2 ordered root-split combinations have independent tensor features, hence determine every row uniquely. This changes observation access, not the computational representation. In the positive example, even one asymmetric root mixture at length three distinguishes B0/B1: if probability lambda of ((aa)a), the difference is (2lambda-1)v/64.

For a finite exact offered probe menu with known feature rows C, fixed nonnegative additive costs (including preparation and measurement), and passive observed span V, full interior identification is possible iff the feature span together with V is R^{d^2}. At least d^2-dim(V) independent extra probes are necessary. A cheapest identifying subset is obtained by sorting probe cost, then taking only rows adding rank modulo V until full coverage. This is the ordinary minimum-weight basis of the vector matroid contracted by V; basis exchange proves optimality, since an optimal basis can replace an element by the first cheaper independent selected row without losing span. The result is exact for fixed known additive costs and exact oracle observations; correlated costs, noisy/data-dependent features, adaptation, partial outputs and latent child laws need different planning. In particular, no experiment with equal features in V resolves this nullspace.

## 4. Finite noisy measurements: safe LP outer region

For a finite substring-closed set, suppose simultaneous declared TV bounds TV(P(w), Phat(w))<=epsilon_w hold; the estimates are proper. Build Chat_w from the same known split weights and estimated child laws. Independent product coupling gives
TV(C_w,Chat_w) <= delta_w = sum lambda_{w,u,v} [1-(1-epsilon_u)(1-epsilon_v)].
Stochastic contraction and triangle inequality imply every true operator satisfies
TV(B(Chat_w),Phat(w)) <= min(1,epsilon_w+delta_w).
This and nonnegative unit row sums are linear constraints with absolute-value slack variables, defining a computable safe **outer** feasible polytope. No claim that all its models satisfy joint nonlinear empirical uncertainty or identify true law. Hypotheses/probe feasibility under exact observation is the special epsilon=0 case (closed domain). For finite candidate fits, row/event bounds and linear support directions can be optimized by LP; confidence statements require the supplied simultaneous statistical bounds, not invented probabilities. For a bracket query with known inputs and fixed feature C, event probability B(C)(E) is linear, hence exact max/min over this region. For new recursive word queries, a certified common row-TV discrepancy r propagates at most 1-(1-r)^(n-1) under shared split coupling and identical leaves: condition on agreement of every earlier child, then each of n-1 stochastic node draws can be coupled to agree with probability >=1-r. This bound is independent of bracket topology but conservative. It is not a new inference time or memory lower bound.

The main practical recommendation is to distinguish passive root predictive score from identifiable executable semantics. Before promising recovery of an internal operation, measure the exact observed tensor-feature span or a justified uncertainty interval, then only pay for split/context probes that can resolve relevant missing directions. If latent structural access is absent or expensive, preserve the ambiguity and use the observed-law model/fallback rather than report a guessed semantic law.

