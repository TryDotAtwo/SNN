# Almost-sure STOP is undecidable for bounded-rank normalized-square raw models
2026-12-31. Independent critic theorem, no corpus or model fit. This extends the earlier signed subsequence-kernel universal positivity obstruction to the **properness of an everywhere positive normalized causal law**. The source/control are mathematical constructions only.

## Exact statement

Let a finite alphabet contain distinct raw count symbols $x_1,\ldots,x_n$, one raw loop symbol (z), and a separate STOP (not emitted into history). Define (C_u(h)) as the number of ordered subsequence embeddings of a finite pattern (u) in raw prefix (h). Consider causal amplitudes which are finite signed integer linear combinations of these counts, and at each history predict

$
Q_y(h)=\frac{B_y+a_y(h)^2}{1+\sum_j a_j(h)^2},\qquad B_y=1/(n+2).
$

Every next-symbol row is exactly proper and full support. Nevertheless there is no total computable algorithm deciding whether the raw chain terminates at STOP almost surely, even with pattern length at most 5, integer coefficients of absolute value at most 12 (signed 5-bit values), only two nonzero output amplitudes, and a uniform strictly positive base. Here the finite alphabet and number of terms may grow with the instance; we make no fixed-alphabet or ternary-unique-feature claim. In fact it is undecidable to distinguish the two promised cases:
1. STOP is at least (\min(B_{STOP},1/3)>0) at every history, hence has bounded expected generation length.
2. Some finite reachable history has a strictly positive conditional probability of never stopping.

## Reduction and bounded code

By the Davis–Putnam–Robinson–Matiyasevich theorem, feasibility of an integer polynomial equation over nonnegative integers is undecidable. Primary culmination: Yu. V. Matiyasevich, *Diophantine representation of enumerable predicates*, Izvestiya Mathematics 5 (1971), DOI 10.1070/IM1971v005n01ABEH001004. The number-theoretic theorem is classical; the following reduction addresses this causal model class.

Compute the two nonnegative-coefficient sides of the equation with a finite acyclic arithmetic circuit. Introduce a nonnegative integer variable for every input and wire. Implement every gate using one zero equation of a form (y=0, y=1, y=x, y=x+v, y=xv), plus equality of the two final outputs. Use at most one constant-one wire, with copies for fanout. Insert copy trees so each variable is used in at most two further equations, including the final equality, and ensure that repeated operands within a gate are distinct copied wires. Thus every variable occurs in at most three equations (one definition plus two uses). Inputs are unconstrained. All of these transformations preserve existential solutions, because copies and gates impose precisely the original circuit arithmetic.

Let (E_j(N)) be each equation's left-minus-right polynomial, and put **(P(N)=\sum_j E_j(N)^2)**. It has degree at most four, is nonnegative integer-valued, and equals zero exactly on solutions. Expand in the binomial basis (\prod_i {N_i\choose k_i}). This is an effective integer-coefficient expansion by finite differences. In each individual squared gate polynomial, every nonconstant binomial coefficient has absolute value at most 4: (N_i^2=2{N_i\choose2}+{N_i\choose1}), multiplication gates have distinct variables, and all other terms are linear or cross products. Each nonconstant multi-index contains some variable i, which occurs in at most three equations; hence its total coefficient has absolute value at most 12. The constant term is at most 1 (only the unique constant-one equation contributes). Total degree remains at most 4.

For history counts (N_i=C_{x_i}(h)) and (t=C_z(h)), each product (t\prod_i{N_i\choose k_i}) equals the sum of (C_u(h)) over distinct ordered permutations of the multiset containing k_i copies of x_i and one z. This partitions all selected position subsets by their actual left-to-right labels: no factorial or multiplicity factor is missing. Distinct multi-indices give disjoint pattern menus. Thus (tP(N)) is effectively a signed count linear combination of rank at most 5, each coefficient still bounded by 12. The extra loop amplitude is simply (t).

Define (a_z=t, a_{STOP}=tP(N)) and all remaining (a_y=0). These descriptors are finite, actual bounded coefficients and rank; model size and alphabet intentionally unrestricted. At every raw history the local normalizer is strictly positive, so the chain is well-defined.

## Dichotomy: properness iff NO integer solution

If there is no solution, integer nonnegativity implies (P(N)\ge1) on **every** history. At t=0, STOP is uniform. At integer t≥1,

$
Q_{STOP}=\frac{B_{STOP}+t^2P^2}{1+t^2(1+P^2)}\ge
\frac{t^2P^2}{3t^2P^2}=1/3.
$

The denominator bound uses (1\le t^2P^2) and (t^2\le t^2P^2). Thus survival after j steps is at most ((1-\epsilon)^j) with $\epsilon=\min(B_{STOP},1/3)$, even under all history dependencies. The expected number of draws including STOP is at most (1/\epsilon), hence the law on stopped finite raw strings has mass 1.

If a solution N* exists, first emit a finite raw prefix with exactly those x counts and at least three z symbols. Every prescribed finite prefix has strictly positive probability by full support. Thereafter consider only z continuations; x counts remain N*, so P=0 invariantly. At t≥3,

$
Q_z(t)=\frac{B_z+t^2}{1+t^2}=1-\frac{1-B_z}{1+t^2}.
$

The probability of all subsequent draws being z is the limit of the decreasing finite-cylinder probabilities (\prod_{t\ge t_0} Q_z(t)). It is strictly positive, for any integer (t_0\ge3), since the elementary product lower bound yields

$
\prod_{t\ge t_0}(1-u_t)\ge1-\sum_{t\ge t_0}u_t
\ge1-\frac{1-B_z}{t_0-1}>0,
quad u_t=(1-B_z)/(1+t^2)\le(1-B_z)/t^2.
$

The final sum bound follows from the integral of x^-2 from t0−1. Multiplying by the positive finite-prefix probability gives strictly positive total nontermination probability. Therefore the stopped finite-string mass is strictly below 1. This completes a many-one reduction: deciding a.s. STOP would decide whether the Diophantine system has no solution.

## Deployment consequence, not a hardness claim for one encoding

Local row normalization does not establish a proper complete-string model. A positive constant reserve is a mathematically sufficient, portable fallback for an unrestricted count architecture. For example (Q'_y=[B_y(1+\lambda S)+a_y^2]/[1+(\lambda+1)S]), (S=\sum a_y^2,\lambda>0), guarantees (Q'_y\ge B_y\lambda/(1+\lambda)); a history-dependent base additionally needs a uniform positive STOP floor. Reserve price and actual likelihood must both count. It is not necessary for all proper models: bounded feature amplitudes already suffice, and some unbounded models can be proper for other reasons. No complete general certificate/repair that always decides the original a.s.-STOP property is possible in this model class. This is logically different from undecidability of arbitrary programs or inability of one numerical storage format; it applies to the exact raw law with tiny nonnegative rational output rows.

## Executable source control

`pretrain_critic_stop_undecidability_20261231.py` implements finite gate-polynomial squaring, exact finite-difference binomial transform, multiset pattern expansion and independent subsequence DP for actual interleaved prefixes. Three constructed circuit instances, including an explicit no-root one and a rooted one, yield 13,986 exact equalities/inequalities over 2,997 raw prefix laws; max observed rank five, max observed absolute coefficient six (the general bound 12 is proved above). The 2,991 nonzero-P prefixes satisfy the proven STOP lower bound; rooted prefixes at t=3 satisfy exact loop law and positive infinite-product lower. An exhaustive small cube is only a control, not the undecidability proof. No data, GPU, or language quality claim.
