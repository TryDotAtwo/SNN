# Exact identification, obstructions, and resource-preserving execution

This annex records mathematical results for discovering portable discrete operations and representations from raw demonstrations. It distinguishes finite exact equation consistency, population-law identification, finite empirical fit, and execution of a *fixed* learned law. These are not interchangeable. The results neither assume a particular neural architecture nor assert that every raw language admits the structures considered below.

## 1. Unbounded hard consistency has genuine undecidability barriers

### 1.1 Unknown radix, partially observed digit alphabet

**Proposition.** There is no total decision procedure for the following finite-input problem. The input is a finite set of opaque one-digit tokens and exact addition/multiplication demonstrations involving them. The operations are known ordinary nonnegative integer addition and multiplication. Choose any radix $b\ge 2$ and an injective assignment of the observed tokens into $\{0,\ldots,b-1\}$ satisfying all demonstrations. Unobserved digit tokens may complete the radix. No computable universally sufficient radix bound exists for positive instances.

**Proof.** By the Davis–Putnam–Robinson–Matiyasevich theorem, feasibility of integer polynomial equations over nonnegative integers is undecidable. Write a given polynomial as the difference of two nonnegative-coefficient polynomials and compile equality of these into finitely many binary arithmetic gates, identifying their output registers. Constants are obtained from $z+z=z$, $u^2=u$, $z\ne u$, forcing $z=0,u=1$. Enumerate the finitely many equality partitions of all registers, keeping the two constant registers distinct. For each partition introduce one opaque digit per class and translate every gate into a demonstration. A solution of the original polynomial supplies its register equality partition, hence an injection of tokens into some radix larger than every register value. Conversely a feasible digit assignment gives a solution of the original equation. A terminating decision method on all such finite partitions would decide the original problem. This is a finite Turing reduction; no polynomial-time reduction is claimed. Direct enumeration of radices and their finite injections semidecides positive instances. A total computable sufficient bound on the radix would turn this enumeration into a decision procedure. □

The alphabet size may grow with the instance; a digit can be a delimited multibyte raw token. This result does not apply when the entire alphabet is known to have exactly $b$ digits, the radix is independently bounded, or a specific tractable algebraic design is established.

### 1.2 Unbounded associative latent carrier

**Proposition.** Suppose exact observed words receive opaque labels, and a candidate must interpret them as products in one associative monoid, with an injective observation map on the carrier. The observed label alphabet is finite per instance; additional labels and a carrier of unspecified size are allowed. Hard consistency is undecidable, even if the carrier must be finite but its order is unbounded.

For an unrestricted carrier, impose equalities between the words with equal observed labels. Their least free-monoid congruence gives the universal quotient. Consistency holds exactly when no unequal-label pair becomes equal in this quotient: all candidate morphisms factor through it, and if no forced collision occurs, the quotient itself supplies a consistent abstract interpretation.

Post's undecidable Thue word problem gives a reduction. Given finitely many defining word equations and a pair $s,t$, list their relation sides and the queried words. Enumerate finite equality partitions of this list honoring every given equation and placing $s,t$ in different classes. Give each class a distinct opaque observed label. Some such observation instance is consistent exactly when $s,t$ are distinct in the presented monoid. This partition enumeration matters: treating unrelated equation sides as different labels by default would impose unintended disequalities.

For the finite-carrier assertion, use Slobodskoi's undecidability of the universal theory of finite groups. Deciding finite satisfiability of conjunctions of group equations and inequations would decide that universal theory by negation and finite disjunctive normal form. Encode identity $e$, generators $x_i$, and their inverses $h_i$ as positive raw tokens with equations
$$
ee=e,\quad ex_i=x_ie=x_i,\quad eh_i=h_ie=h_i,\quad x_ih_i=h_ix_i=e.
$$
Translate group words into positive words in these tokens, and apply the same finite equality-partition construction. In any satisfying associative carrier these generators generate a group with identity $e$; when the carrier is finite, that group is finite. Conversely every finite group solution is an associative solution. This proves the stated undecidability. Enumeration of all finite multiplication tables and assignments semidecides positive finite-carrier instances; hence no computable sufficient bound on their orders exists in general. □

A noninjective classifier need not give equal hidden states to two equal observed labels. That contract, a fixed finite output bank with globally injective readout, and soft likelihood with positive reserve are outside the reductions. Neither proposition asserts undecidability of finite soft-likelihood pretraining.

**Resource-bounded alternative.** For an actual finite portable checkpoint $C$ with a proper raw law, a paid loss
$$
L(C)=-\log_2 P_C(D)+8|C|_{\rm bytes}
$$
is at least its byte fee. An incumbent with certified upper $U$ therefore limits every possibly improving checkpoint to at most $\lfloor U/8\rfloor$ bytes. This is a derived finite candidate domain, not a guessed bound on a parameter's numerical magnitude. Complete finite search still requires a decidable reader and a uniformly total evaluator with an exact finite comparison, or explicit resource-bounded model semantics. Byte length alone cannot establish termination of arbitrary embedded programs. Structural pruning and resource-capped searches must preserve an unresolved bound rather than confuse a budget refusal with inconsistency.

Foundations: Y. V. Matiyasevich, *Diophantine sets*, Russian Mathematical Surveys 27(5), 1972, [DOI](https://doi.org/10.1070/RM1972v027n05ABEH001386); E. L. Post, *Recursive unsolvability of a problem of Thue*, JSL 12(1), 1947, [DOI](https://doi.org/10.2307/2267170); A. M. Slobodskoi, *Undecidability of the universal theory of finite groups*, Algebra and Logic 20, 1981, [paper record](https://www.mathnet.ru/eng/al1725). The reductions are adaptations of these classical obstructions to the observation contracts above.

## 2. What endpoint-only observations can and cannot identify

Fix an independently specified raw path extractor. Inputs are ordered raw edge-symbol words, and observations are only endpoint answers. No intermediate types or operations are supplied.

### 2.1 Architecture-independent finite-data tests

For an arbitrary deterministic typing $\phi:E\to[K]$, a decoder receiving only the typed word $\phi(w)$ can fit all finite hard observations $(w_i,y_i)$ iff every unequal-answer pair of equal length differs at some typed coordinate. Necessity follows from equality of decoder input; sufficiency follows from finite typed-word lookup with arbitrary reserve elsewhere. This is a criterion for *some* decoder, not for a compact operation table. Even this problem is NP-hard for fixed $K\ge3$: for each graph edge $e=(u,v)$, use two observations $z^{l_e}u\mapsto0$, $z^{l_e}v\mapsto1$, choosing distinct positive $l_e$. The only unequal-answer constraints at each length are exactly $\phi(u)\ne\phi(v)$, giving graph coloring (no raw symbol is preassigned a color).

For soft observations, group identical typed words $g$; their counts $c_{gy}$ give the maximum empirical log likelihood of any proper categorical decoder as $\sum_{g,y} c_{gy}\log_2(c_{gy}/c_g)$, and maximum correct count as $\sum_g\max_y c_{gy}$. These are exact finite-sample oracle ceilings, valid as bounds before choosing a compositional decoder. Further mandatory coarsening cannot improve them. They are not population generalization estimates.

### 2.2 Complete endpoint laws do not remove latent gauge

Let all entries be strictly positive in an unrestricted $K\ge2$ finite stochastic bilinear semantic algebra: leaf distributions $v_e$, normalized basis-pair rows $T$, and column-stochastic readout $R$. For any invertible $U$ with $\mathbf1^\top U=\mathbf1^\top$, define
$$
v'_e=Uv_e,\qquad T'(x,y)=U T(U^{-1}x,U^{-1}y),\qquad R'=R U^{-1}.
$$
The transformed inner state at every tree node is $U$ times the old state. Thus every tree answer law is unchanged, as is every fixed mixture of trees or paths. The transformed basis-pair rows sum to one; finite strict positivity is an open condition, so sufficiently small rational perturbations of the identity remain proper. In particular $U=I+\epsilon h\mathbf1^\top$, with nonzero $h$ summing to zero, gives a nontrivial continuous family. Even all observable tree laws generally do not identify hidden types up to permutation. This does not contradict identifiability of more constrained models such as anchored or hard-emission models. Actual finite code pricing can choose among equivalent representatives but likelihood alone cannot distinguish them.

For contextual matrix edge products the analogous transformation $M_{uv}'=G_u^{-1}M_{uv}G_v$, $\alpha'_u=\alpha_uG_u$, $f'_{v,y}=G_v^{-1}f_{v,y}$ telescopes exactly; $G_v\mathbf1=\mathbf1$ preserves row sums. Proper stochastic semantics also require nonnegativity of the transformed matrices and readout; sufficiently small perturbations suffice for strictly positive finite tables. Lexical parameter ties can forbid these per-vertex changes.

### 2.3 Positive identification contracts

Given known operations/readout/other edge types, each population context in which the tested unknown distribution $p$ occurs exactly once yields $q_c=R_c p$. The stacked matrices restricted to $\mathbf1^\top h=0$ identify $p$ iff they have rank $K-1$ at an interior $p$: a missing tangent direction permits both signs of a sufficiently small perturbation. At a boundary the exact criterion is whether the feasible simplex intersection is a singleton. Repeated occurrences of an unknown tied type produce polynomial, not linear, equations. Joint Jacobian rank gives local identification only under appropriate regularity; global uniqueness is stronger. One sampled label is not an observed population probability vector.

A genuinely stronger design uses three conditionally independent views of the *same* latent draw $Z$, with weights $\pi_z>0$ and unknown stochastic views $A_1,A_2,A_3$. If the first two have full column rank $K$ and the third has distinct columns, the joint tensor identifies these parameters up to permutation. Indeed the marginal $M=A_1\operatorname{diag}(\pi) A_2^\top$ has an invertible $K\times K$ subblock $I,J$. The third-view slices satisfy
$$
M_k[I,J]M[I,J]^{-1}
=A_1[I,:]\operatorname{diag}(A_3[k,:])A_1[I,:]^{-1}.
$$
A linear combination with distinct eigenvalues exists because the third columns differ. Its eigenvectors extend to full $A_1$ through $M[:,J]M[I,J]^{-1}$; column normalization and the simultaneous diagonals recover $A_1,A_3$, then $M$ recovers $\pi,A_2$. Separate observations of repeated lexical strings with fresh latent draws do not provide this joint tensor. See E. S. Allman, C. Matias, J. A. Rhodes, *Identifiability of parameters in latent structure models with many observed variables*, Ann. Stat. 37(6A), 2009, [DOI](https://doi.org/10.1214/09-AOS689).

A different exact sufficient design uses a known finite Abelian carrier $G=\prod_c\mathbb Z/q_c$, known additive composition, and an injective known endpoint encoding. Let $Ax=y$ give the signed occurrence counts of unknown edge types. The integer Smith form $D=UAV$ converts this to independent equations $d_i z_i=(Uy)_i$, $z=V^{-1}x$, with free remaining coordinates. Consistency requires divisibility in $G$ and zero remaining observation rows. The solution space, if nonempty, is an affine coset of
$$
\prod_{i\le r} G[d_i]\times G^{m-r},\qquad G[d]=\{g:dg=0\}.
$$
A new incidence-row answer is forced iff the row $aV$ annihilates this kernel, even when the individual hidden labels are not forced. Each cyclic component of its possible outputs is a computable translated subgroup, using the gcd of the modulus and the row coefficients times the respective kernel steps. Thus absence of single-edge anchors does not itself imply impossibility. Conversely this result supplies no reason to suppose a natural unknown relation system is Abelian. Smith-normal-form foundation: R. P. Stanley, *Smith normal form in combinatorics*, JCTA 144, 2016, [DOI](https://doi.org/10.1016/j.jcta.2016.06.013).

## 3. Shared readout capacity, independent of routing computation

Consider a nonempty finite collection of inputs with known target labels, with positive counts $n_y$ on the observed label set $Y$, total $N$, and $K\ge1$. The output probability on each input lies in the convex hull of at most $K$ shared proper categorical rows. Routing may depend arbitrarily on input and may even know the target. This deliberately optimistic relaxation gives rigorous capacity bounds before choosing an actual router.

For any set of rows $q_j$,
$$
\sum_i P(y_i\mid x_i)\le\sum_y n_y\max_{1\le j\le K}q_j(y)
\le\sum_{j=1}^{\min(K,|Y|)}n_{(j)},
$$
where $n_{(j)}$ are the decreasing counts. The last objective is convex in each row; a maximum over the product of simplices can be attained at vertices, hence at $K$ point-mass rows. The bound is tight with oracle routing. More than $K$ distinct target labels cannot all have correct probability strictly greater than $1/2$.

There is also an exact oracle optimum for log loss, not just a bound:
$$
\min_{\mathcal P:\,|\mathcal P|\le K}
\left[\sum_{g\in\mathcal P} n_g\log_2 n_g-\sum_y n_y\log_2 n_y\right],
\qquad n_g=\sum_{y\in g}n_y.
$$
For fixed rows the best mixture for a known label is a maximizing row; choose its index deterministically for each label (ties arbitrary). Conversely for a fixed assignment partition the maximizing rows are the empirical distributions on their assigned label groups. Optimizing over the finite assignments proves the formula. If one additional row is a fixed common baseline, assign its label group its fixed cost $-\sum_{y\in g} n_y\log_2 b(y)$, rather than its empirical entropy; the other groups retain the same formula.

The same bounds apply to probabilities assigned to disjoint complete raw answer cylinders, even with residual mass outside the bank, because cylinder masses form subprobability rows. They do not apply to a distinct unrestricted context-dependent background row unless that row is included in the contract. Under independent draws with an infallible success verifier, mean attempts $N^{-1}\sum_i 1/p_i$ is at least the reciprocal of mean correct mass, by Jensen, with infinity if a required success has zero probability. Capped success is averaged **after** applying $1-(1-p_i)^k$; capped oracle attempts similarly use $[1-(1-p_i)^k]/p_i$, with the continuous value $k$ at zero. These are oracle-retry metrics, not a deployable verification or execution-time claim.

## 4. Exact strict semantic equivalence of precedence grammars

Consider a fixed operator alphabet interpreted as strict binary maps on a common carrier, extended by an absorbing undefined value $\bot$. A grammar is a total weak order of precedence levels and a common left/right association convention per tied level. On any flat sequence it specifies a Cartesian tree, with a total order of occurrence priorities (lowest priority rank is root; ties resolved by occurrence position according to association). Explicit brackets delimit recursive subexpressions.

For two such grammars, call an ordered operator pair $(f,g)$ *changed* if their relative parent decisions on $x f y g z$ differ. If every carrier element is expressible as an atom, then their strict values coincide on all valid expressions iff every changed pair satisfies the universal mixed-association identity
$$
g(f(x,y),z)=f(x,g(y,z)).
\tag{1}
$$
Necessity uses the two-operator expression itself. For sufficiency, take the new root occurrence of a flat interval and promote it along its old Cartesian ancestor path. Each crossed ancestor has old priority before the promoted occurrence, but new priority after it; hence its ordered pair is changed. Every rotation preserves value by (1). The resulting children are exactly the old Cartesian restrictions to the two child intervals: when promoting from the old left subtree, for example, the old root remains the minimum old priority in the new right interval. Induct on the intervals, then on explicit bracketed expressions. Strict propagation makes the argument valid including undefined subexpressions. Unlike a heap-ordered Cartesian grammar, a completely arbitrary nontransitive shift/reduce preference table need not satisfy this proof.

For learned rational-function operations, (1) must compare *both* values and definedness. On common defined inputs, cross-multiplication of rational polynomials decides rational identity, not equality of the original domains. Every intermediate denominator in each strict evaluation contributes an exclusion, including factors later canceled by simplification. A sufficient exact certificate of equal domains is equality, up to nonzero scalar, of the products' squarefree exclusion polynomials after clearing denominators while recording every prior exclusion; domain identity can also have other proofs. Handle identically zero exclusions/empty domain separately. A nonzero rational identity difference on a nonempty common Zariski-open rational domain yields a rational separating triple. A difference between formal domain polynomials alone need not give a separating rational point. For finite observed carriers, or rational carrier elements not writable as atoms, the necessity of a raw witness is restricted to reachable/writable values.

### Resource-preserving rebracketing

Even a single fixed grammar can exploit independently certified neutral pairs without changing the model. On operand interval $I=[i,j]$ with old Cartesian root $r$, admit a new root $k$ when every ordered pair between $k$ and its old ancestors is neutral. Promotion gives the old restricted Cartesian children, so applying this criterion recursively produces a sound tree family (not claimed to contain all equivalent trees). If $G_I$ is the bit mask of admitted roots, with $G_I=\varnothing$ for a leaf, and $A(o),B(o)$ are occurrence masks for neutral pairs $N(o_p,o)$ and $N(o,o_p)$, then
$$
G_{[i,j]}=\{r\}\cup(G_{[i,r]}\cap A(o_r))\cup(G_{[r+1,j]}\cap B(o_r)).
$$
No tree enumeration is needed to determine this admitted set.

For any valid canonical-result size summary and monotone local declared work/peak contract, compute bounds bottom-up. Because all admitted roots give the same *canonical* interval value, the meet of their valid canonical-width upper bounds can be used for the parent, regardless of the executed root. Do not shrink unreduced local scratch by this meet. For eager evaluation of two children, left first gives work $W_L+W_R+w_k$ and peak
$$
\max(P_L,s_L+P_R,m_k,s_L+s_R),
$$
where $s_L,s_R$ bound retained canonical results and $m_k$ includes local operands/output/scratch. Reverse the order for the other choice. Keeping nondominated pairs and backpointers gives the exact Pareto frontier of these declared bounds in the admitted family, since every parent combination is coordinatewise monotone. This does not prove minimum physical wall time or minimum memory across arbitrary evaluators. Rational-polynomial width summaries can use homogeneous numerator/denominator lifts, bit-length sums for products and $\lceil\log_2 m\rceil$ extra bits for $m$-term signed sums; no exact interval-value computation is required.

Full deployment must charge planning, coefficient preparation, actual parser/checkpoint, chart bit masks, frontier records and arithmetic limbs in addition to execution. If the original tree already meets the requested feasibility contract, or planning cannot justify its full price, retain that exact evaluator. A budget-refused plan is not certified feasible. Exact-value profiling would already solve the one-shot expression and cannot be counted as free preparatory work.

## 5. Exact normalized equivalence for a common visible stack discipline

Let the finite raw token alphabet have a **shared** partition into internal, call, and return symbols. Balanced words are generated by empty/internal words, concatenation, and matched wrapping. A finite weighted visibly pushdown machine A with $n_A$ controls has nonnegative rational balanced transfer $M_A(w)$ independent of any deeper stack. Its recurrence is
$$
M(\epsilon)=I,\quad M(a)=T_a,\quad M(uv)=M(u)M(v),\quad
M(cwr)=\sum_g C_{c,g}M(w)R_{r,g}.
$$
This is a unique transfer for the raw word, not a count of alternative concatenation-grammar derivations. For finite answer set $Y$, let $a_y(w)=\alpha M(w)f_y$ and $Z=\sum_y a_y$. Output is $q_y=a_y/Z$ where $Z>0$.

When both models A,B have positive total mass for every balanced word, compare $X(w)=M_A(w)\otimes M_B(w)$. Concatenation is matrix multiplication, wrapping is a fixed linear tensor-product wrapper summing over both stack labels. Normalized laws are equal exactly when all linear forms
$$
(\alpha_A\otimes\alpha_B)X(w)(f^A_y\otimes f^B_{\rm tot}-f^A_{\rm tot}\otimes f^B_y)
$$
vanish for all balanced words. Build an exact rational basis of actual-word matrices by closing the empty/internal matrices under every wrap and ordered product of retained basis rows, processing new independent rows until stable. Linearity and bilinearity imply that a stable span contains every actual word matrix; testing the forms on its actual basis words decides equality. The ambient dimension $D=(n_A n_B)^2$ bounds the retained construction DAG size and gives a separating word of construction height at most $D-1$, expanded token length at most $2^D$, if unequal. The DAG is a compact witness, not free oracle input; exact rational limbs and expanded query length matter. A common positive control with suitable nonzero initial/final and self transfers is one readily checkable positivity certificate.

For arbitrary nonnegative weights with zero total, suppose each candidate uses a declared constant proper fallback $b$ on the same public answer set. Boolean support under product and wrap is determined exactly by operand support masks. Keep a separate span per reachable pair of support masks, using vectors
$$
(1,\operatorname{vec}M_A,\operatorname{vec}M_B,\operatorname{vec}(M_A\otimes M_B)).
$$
Concatenation is componentwise bilinear, wrapping linear, and the result sort is determined by child sorts. Use support only from actual nonnegative basis words, not from signed linear combinations. Within each sort availability is fixed: test paired cross products when both active, $a^A_y-b^B_y Z_A$ (or its symmetric version) when only one active, and fallback equality when neither active. If availability is itself public, compare it separately. The total retained-basis bound is
$$
2^{n_A^2+n_B^2}(1+n_A^2+n_B^2+(n_An_B)^2).
$$
This support argument does not apply to arbitrary signed cancellation or an unrestricted history-dependent fallback.

**Identification rather than equivalence.** For the *unnormalized* series $F_y$ define a nested Hankel matrix by actual balanced words $u$ and one-hole raw contexts $(C,y)$, with entries $F_y(C[u])$. In the reachable transfer algebra, the invisible space is the largest two-sided ideal invariant under all wrappers inside the root-readout kernel. Intersect that kernel repeatedly with the inverse images of left/right multiplication by span basis rows and all wrappers. Stability gives exactly all context kernels. The quotient is the canonical observable linear nested-string algebra, with dimension equal to Hankel rank; it is not necessarily the smallest control/stack count or physical code.

If an independently proved rank bound $r$ and invertible $r\times r$ actual word/context block are known, exact raw context queries of each basis product, wrapper, generator and root readout recover the entire observable algebra in that basis. Without a proved rank cap, passive finite data cannot certify absence of new directions. Without unnormalized observations the per-word mass scale is unobserved, so this canonical unnormalized identification conclusion does not follow from normalized equivalence.

The common visibility discipline is essential. Finite operator-dependent summaries may be compiled into visible frames, but arbitrary bigint semantics or arbitrary parsers need not admit that representation. A different partition requires a separately proved common refinement or compiler. This is an adaptation of known weighted automata span/Hankel methods, not a solution to general context-free equivalence. See S. Kiefer et al., *On the complexity of equivalence and minimisation for Q-weighted automata*, LMCS 9(1), 2013, [paper](https://lmcs.episciences.org/908), and G. Labai, J. A. Makowsky, *Hankel Matrices for Weighted Visibly Pushdown Automata*, LATA 2016, [preprint](https://arxiv.org/abs/1512.02430). General probabilistic pushdown language equivalence has a different status; see Forejt, Jančar, Kiefer, Worrell, *Language equivalence of probabilistic pushdown automata*, Information and Computation 237, 2014, [DOI](https://doi.org/10.1016/j.ic.2014.04.0625).

## 6. A causal support certificate for exact fresh-answer execution

Consider a proper causal renewal process over raw bytes, whose events are nonempty finite words sampled at boundaries from laws depending only on the emitted prefix and any causal latent state. The segmentation and pending event are marginalized, not assumed known. Suppose a positive-probability observed prefix $x$ has length $T$.

**Synchronizer lemma.** If no event launched at $i<T$ in any possible latent state can have $x[i:T]$ as a strict prefix of its supported complete word, the posterior boundary probability at $T$ is one. Every matching trajectory ends at a boundary or has one such strict pending event; positivity excludes the latter exactly. This is an entire-posterior statement.

A useful sufficient condition is a novel final byte $c$, absent from all available raw history since reset, when every pre-marker event either cannot emit an unobserved $c$, or can emit it only as its last byte. In particular, any unchanged causal interval copy samples solely from already emitted history, so cannot cover the first such $c$; a one-byte literal ends there. Other native arms must be inactive before the marker or satisfy the same support condition. A generic novel multibyte pattern is insufficient, since an earlier launch can cover its suffix and continue. Transformed/edit copy and any pre-existing donor history require independent guards.

**Mode certificate.** At this synchronized boundary, suppose a learned native event emits a particular complete nonempty word $w$ with sublaw mass $gq(w)>1/2$. The full model assigns at least this probability to its raw cylinder, since all other path masses are nonnegative. For a prefix-free external first-hit answer convention, require $w$ to be a valid completion with no earlier first hit. Every other complete answer is disjoint from this cylinder, so $w$ is the unique unrestricted first-hit mode. For every proper prefix $u$ of $w$ and its next byte $b$,
$$
P(b\mid xu)=P([ub]\mid x)/P([u]\mid x)\ge P([w]\mid x)>1/2.
$$
Thus byte-greedy generation produces exactly $w$. More generally a certified boundary lower $A$ and uniform boundary-state native sublaw lower $\beta$ give the same result if $A\beta>1/2$.

A fresh **mode-only** consumer can therefore check the actual frame, synchronization/activation, evaluate the learned exact semantics and render $w$, then emit it without background probability replay when this strict certificate holds. If any guard fails use the full existing posterior/greedy route; a resource refusal is not a change to the law. Actual probability scores, arbitrary sampling, live state snapshots and later continuation require their own correct computation. This proves equality to the frozen model's greedy/mode answer, not correctness relative to an external task. It does not imply that an externally length-framed process stops after $w$.

## Conclusions and remaining gap

These results show why a general learner should price and select observable semantics rather than insist on private latent identities, derive finite domains from physical resources and total semantics, exploit exact structure only with a proved or measured applicable contract, retain a proper fallback, and report unresolved candidates. They also show that apparently successful finite lookup or endpoint fit cannot alone prove semantic invention. Exact algebraic reduction, visible-span equivalence, and support certificates can remove real computation while preserving a learned law. None establishes a universal low-bit learning speed advantage, equivalence of arbitrary raw-language architectures, comparable performance against general large language models, or GPU throughput. Those require separate measured, independently frozen quality and full-resource evaluations.
