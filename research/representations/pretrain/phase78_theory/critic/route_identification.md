# Observable operator-routing identifiability from population laws

Source-only theorem, 31 December 2026. No data, fitting, or empirical claims. This is a kernel-identification criterion for a declared finite observable interface; it is not an inference that finite raw posterior counts give exact population laws.

## Model and observation interface

There is a finite set of operator IDs (J), a finite set of given contexts (c), and for each context a nonempty known availability subset (A_c\subseteq J). Each available operator has a known proper output law (K_{cj}) on a finite observable outcome set (Y_c) (extend by zero to a common union if useful). The laws and the observed native mixture laws (q_c) are rational. They may be distributions over complete finite output words, not merely abstract operator labels. The outcome contract and availability are assumed fixed and known. Empty availability uses the declared outside base path, not a routing equation.

Tickets are one shared nonnegative integer vector (t\in\mathbb N^J). When (d_c(t)=\sum_{j\in A_c}t_j>0), the native law is
\[
Q_c(y;t)=\frac{\sum_{j\in A_c}t_j K_{cj}(y)}{d_c(t)}.
\]
When (d_c=0) the specified decoder uses the uniform mixture over (A_c). Other declared zero fallback laws can be substituted if fixed and known. We observe the **whole conditional native laws** (q_c); neither the native route labels nor the individual hidden operator choices need be observed.

## Exact feasibility and projective identification

Fix a proposed support (S=\{j:t_j>0\}). Contexts with (A_c\cap S=\varnothing) impose exactly the uniform-fallback-law equality (q_c=|A_c|^{-1}\sum_{j\in A_c}K_{cj}). If one fails, this support is impossible. For each remaining context and outcome, form the rational matrix
\[
M_{(c,y),j}=1_{j\in A_c\cap S}\big(K_{cj}(y)-q_c(y)\big),\qquad j\in S.
\]
Then a positively supported ticket vector fits all declared laws iff (M t_S=0), (t_S>0), together with the fallback checks. This follows simply by multiplication by the positive denominators; no moment approximation. The empty support is allowed if all fallback checks hold.

For (S\ne\varnothing), strictly positive real feasibility is equivalent to strictly positive rational feasibility, and hence to a nonnegative integer ticket representative of exactly this support before any byte cap. The matrix has a rational nullspace basis; approximate the coordinates of one positive real nullvector by rationals in that basis, retaining all strict inequalities, and clear positive denominators. Equivalently, solve rational linear feasibility with (t_j\ge1) for (j\in S), permissible by homogeneous scaling. This removes arbitrary denominator cutoffs from **mathematical feasibility**, but supplies no small coefficient or small physical code guarantee.

If one positive vector exists, the span of all strictly positive feasible vectors equals \(\ker M\): for any nullvector (u), sufficiently small positive and negative displacements of that reference in direction (u) remain positive. Therefore, at this support the projective ticket ray is uniquely determined exactly when \(\dim\ker M=1\). If dimension exceeds one, a rational nonparallel direction gives a second positive rational (and hence integral after scaling) representative. This statement is before imposing finite ticket/code caps. Disconnected coavailability components can in particular have independent unobserved scale gauges.

A global certificate is a finite union over possible support patterns (S\subseteq J), with fallback checks and the same linear feasibility per support. It may be exponential. This describes the admissible set, not an efficient algorithm for arbitrary unknown operators.

## A new context can be identified even when tickets are not

For a new context with known availability (A_*\) and known proper laws (K_{*j}\), retain one feasible old support (S\). If (A_*\cap S=\varnothing), its output law is the stipulated uniform fallback. Otherwise let (d_j=1_{j\in A_*\cap S}), (a_{y,j}=d_j K_{*j}(y)). Compute (q^*_y=a_y\cdot t^0/(d\cdot t^0)\) at any positive feasible reference (t^0_S).

The **whole new conditional law is the same for every positively supported fitting ticket vector** iff
\[
a_y-q^*_y d\in\operatorname{rowspan}(M)\quad\text{for every }y\in Y_*.
\]
Proof. Constancy is equivalent to the linear form ((a_y-q^*_y d)\cdot t) vanishing on the positive feasible cone. By its span property this is equivalent to annihilating \(\ker M\), exactly row-space membership. Sufficiency follows by evaluating at every feasible ticket direction and dividing by its positive denominator. Necessity also yields explicit rational perturbations giving different predictions when the membership fails. Thus a learned route can be behaviorally identifiable without identifying one privileged hidden parameterization.

Exact prior-free prediction intervals can likewise be obtained by linear programming over
\[
t\ge0,\quad M t=0,\quad d\cdot t=1.
\]
Minimize and maximize (a_y\cdot t). This is the closure of the strictly positive normalized feasible set, because mixing any feasible boundary point with a positive normalized reference approaches that point while restoring all positive support coordinates. Outcomes are bounded in \([0,1]\) even if some unused coordinates are unbounded. Rational LP optima give exact infima and suprema over the uncapped real or rational support cone. Boundary optima need not be attained by strictly positive integer-ratio tickets, but rational feasible points approach them. Include every possible old support and its future fallback law, taking the union of possible laws (or outer intervals per outcome). Coordinatewise intervals need not be jointly attainable. The future law is globally identified iff all feasible support cases give the same law. When only an observable projection is declared, these tests apply to that projection, not to unobserved outcomes.

A finite physical checkpoint cap can remove some of these directions or make an otherwise feasible rational law inadmissible. The proper finite-code alternative is exact enumeration, optimization, or certified partial search over the **actual** admitted code grammar, using the uncapped cone as a relaxation. No arbitrary bound on ticket magnitudes follows from this theorem, and no claim of minimum physical bytes from arbitrary LP rounding is made.

## Negative examples and scope

1. Two operators may have identical known outputs on every observed context. Every positive ratio then fits those laws. If their outputs differ on a future context, its law is not identified; if their outputs remain identical there, that future law is identified despite the unknown ratio.

2. Even distinct operators are not enough. Three operators on one observed context emit deterministic (0,0,1), respectively, and the observed law is ((1/2,1/2)). Feasibility requires (t_1+t_2=t_3\), with (t_1/t_2) free. A new availability set that includes only operators 1 and 2 and makes their emitted words distinct has an unidentified predictive law. An operator label need not be distinguishable merely because some other context distinguishes its outputs.

3. Uniform-zero fallback is a real additional branch: on the observed mask \(\{1,2\}\) with disjoint deterministic outputs and uniform observed law, either (t_1=t_2>0) or (t_1=t_2=0\) fits. A future mask \(\{1,3\}\) with distinct outputs, positive (t_3\), and the two old choices gives different laws. Silently turning all-zero masks into positive tickets would discard valid models.

4. These criteria assume the component emission laws (K_{cj}\) fixed and known. With jointly unknown component laws the equations are bilinear; observational mixtures can also have component basis/permutation/mixture gauges. For instance a uniform binary observed law is compatible with equal weights on deterministic opposite outputs, or with both unknown operators individually uniform. It does not identify either latent operation. Additional structural equations, distinct observable compositions/interventions, or a certified restricted model family are needed.

5. A finite source sequence or one answer observation per context is not a population conditional law. Both distinct strictly positive laws give every finite observed sequence nonzero probability. Replacing a one-shot target by an asserted exact one-hot (q_c\) is a different hard-consistency problem and can be incompatible with a proper positive reserve. Likewise a raw continuous renewal law does not directly expose native conditional mixtures or true internal boundary states: old/reserve mass and latent segmentation must be accounted for. The all-use raw likelihood or exact posterior auxiliary is a valid learning objective, not an exact-identification certificate. Approximate posterior counts and observed support do not turn these population equations into an estimate of truth.

## Relevance to causal routing and semantic kernels

A source-only feature acquisition step can compare two actual operators on overlapping causal contexts without access to domain labels. If they emit distinct words, a matched complete or censored arc supplies set-valued evidence: split its exact likelihood responsibility among all operators contributing to that arc, with their real ticket ratios. If they emit the same word, that arc alone cannot distinguish them. Posterior responsibilities are model-dependent; a hidden support birth can evade every single-coordinate derivative, so lack of one-row improvement is not global impossibility.

A causal feature must read only the current state/available already observed fields. Exact source membership/complement equivalence allows lossless **source** candidate reuse with swapped row branches, not future equality. A finite singleton-byte presence/prefix/suffix menu is general as a proposal alphabet, but excludes multi-byte and feature interactions; exhaustion of that menu says nothing about arbitrary learned syntax or operations. Any proposed route must be decoded and compared by whole positive raw prefix/strict-censor likelihood including actual checkpoint price. An unseen mask keeps its specified proper fallback. An independent future panel, frozen before acquisition, can distinguish route generalization from source fit without retroactively choosing features on held-out observations.

The more general lesson is semantic-kernel acquisition, not more ticket codecs: observables constrain compositions of actual operator emissions; rank/row-space distinguishes identified behavioral predictions from hidden gauge, and absence of separating observable compositions is a substantive obstruction. This theorem certifies a known-emission subproblem. It does not establish joint identifiability of syntax, meaning, or a reasoning language model from arbitrary raw text.
