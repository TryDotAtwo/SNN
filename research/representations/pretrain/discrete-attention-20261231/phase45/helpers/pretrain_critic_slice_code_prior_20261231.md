# Exact prefix-payload code-prior posterior over a local slice operator

## Scope

Parent-approved mathematical companion to root's local slice version-space compiler. No corpus, target label for the query, or fitted probabilities. The prior is a declared prefix-bit code prior on the actual SLB payload syntax, **not** the physical byte-padded SLB1 wire price, not empirical confidence, and not a posterior over the full recursive grammar. The operator's child strings are fixed observed/supplied values in this local problem. A full nominal grammar with query-dependent guard/availability (e.g. an unbound root-scoped literal) must include that actual guard/no-prediction event; the present total slice-program theorem does not silently model it as a successful raw answer.

## Proper legal-code subprobability and saturation

Fix child count K and a declared literal identifier alphabet L (finite or countable subset of nonnegative integers, chosen independently of query target). Legal atom encodings in the root actual bit syntax are:
- literal u: 10 followed by Elias gamma(u+1);
- slice (child c, orientation, start/end base bits, offsets a,b): 11 followed by gamma(c+1), three fixed Boolean bits, gamma(a+1), gamma(b+1), with 0<=c<K and a,b>=0.
STOP is a single 0 bit. Each valid program is any finite atom sequence then STOP, including empty. If a different ABI forbids empty, condition on nonempty or track that flag explicitly.

The atom code is prefix-free, and no atom begins with STOP. Write g(k)=2^{-(2 floor(log2(k+1))+1)} for the exact gamma payload mass of nonnegative k. Sum_{k>=0} g(k)=1, by dyadic blocks. Each atom weight is omega(a)=2^{-bitlength(code(a))}. Total admissible literal mass is at most 1/4, total slice mass at most 1/4 because three Boolean bits sum to one and each gamma field has mass one (child index restriction may remove mass). Thus total legal atom mass A<=1/2. STOP mass s=1/2. Every finite valid atom sequence has prior subprobability equal to s times the product of its atom weights. Total valid complete program mass is exactly
    Z0 = s sum_{m>=0} A^m = s/(1-A)<=1.
Either condition on legal complete programs (dividing by Z0), or leave unused code mass outside the declared family. No hidden normalization of training winners. The legal-code normalizer cancels in the posterior given positive exact TRAIN compatibility.

Let M_c be the maximum length of child c across all supplied TRAIN child tuples and the current input's child tuple. For each endpoint offset k<M_c, retain its individual gamma mass g(k). For k>=M_c, clamping makes the endpoint identical on ALL these finite values, but their code masses must be ADDED, not replaced by the minimum-code representative. Put u=M_c+1, b=floor(log2 u); the exact gamma tail mass is
    G_tail(M_c) = (2^(b+1)-u) * 2^(-2b-1) + 2^(-b-1).
Derivation: there are 2^(b+1)-u integers k+1 in [u,2^(b+1)-1], each same weight 2^(-2b-1); all later full dyadic blocks contribute sum_{r>=b+1}2^r 2^(-2r-1)=2^(-b-1). This also works M=0 (tail=1). Finite endpoint classes 0,...,M-1 and M-as-tail, both start/end bases and orientations independently, child gamma and fixed bits included. Compute exact emitted vector (z_1,...,z_N,z_*) of each such atom on all TRAIN rows and current input, aggregate all corresponding positive code masses for identical emitted vectors. This aggregation is only finite observation/query equivalence, not all-input semantic equivalence. All-empty vectors MUST be retained for probability sums; deleting zero-progress atoms is safe for shortest code, not summed prior.

Legal literal atoms can be handled without enumerating countable L: there is at least one TRAIN row. At a current joint position, a compatible literal must equal every row's next target symbol, and all rows must have a symbol remaining; then exactly that literal weight is offered if u∈L. Any other literal is incompatible, since the operator concatenates emissions without later deletion. If L is constrained by a global nominal binding guard, impose the same predeclared legal syntax or separately track query invalidity; do not select L from query answers.

## Exact finite posterior by state-product graph

Let TRAIN pairs be (C_i,y_i), i=1..N (N>=1), with deterministic operator observations; query child tuple C_* fixed, reference word w equal to the incumbent's own prediction, no query target access. The likelihood of a legal program is 1 iff it emits every y_i exactly on C_i, else 0. The code prior is therefore conditioned on the whole compatible version space, not just minimum-code programs. Repeated noiseless identical constraints give no extra likelihood factor; this is not a noisy sample posterior.

Use state s=(p_1,...,p_N,j), all p_i in 0..|y_i|, j either a matching reference-prefix length 0..|w| or absorbing mismatch ⊥. Start all zero. For an aggregated emitted atom vector, retain transition iff z_i equals y_i[p_i:p_i+len(z_i)] for every TRAIN row, with the full matching length. Advance each p_i by len(z_i). If j already ⊥ keep it; otherwise advance by len(z_*) when z_* exactly matches reference substring at j, else set ⊥. Empty query emission preserves reference index; after matching full w, any nonempty extra output goes to mismatch. Combine weights if several distinct atoms induce the same state edge. Include atoms with zero TRAIN progress and nonempty query output, and include self-loop weight from all atoms inducing no state change. STOP at a state is compatible iff p_i=|y_i| for all i; class agree iff additionally j=|w|, otherwise alt (mismatch or premature strict reference prefix).

This graph is finite (product target lengths times |w|+2). Assign rank sum_i p_i+j' with j'=j or |w|+1 for mismatch. Every nonself edge strictly increases this rank, so removing self-loops leaves a DAG. The sum of weights leaving any state, and in particular self-loop weight W_ss, is at most legal atom mass A<=1/2. Exact backwards recursions for total compatible suffix-code mass are:
    U_s = [s_stop * 1{STOP-compatible agree at s} + sum_{t != s} W_st U_t] / (1-W_ss),
    V_s = [s_stop * 1{STOP-compatible alt at s} + sum_{t != s} W_st V_t] / (1-W_ss).
The divisions sum all possible repeated self-loop atoms by their convergent geometric series (or direct first-step identity). All operands exact rational, denominator positive. Incompatible STOP/atom continuations contribute zero. Every legal compatible finite atom sequence has exactly one state trajectory, and aggregated atom weights include all syntactic aliases independently, so no missing/double mass. Termination of this finite arithmetic recursion does not require output materialization or a chosen offset/grammar-depth cap.

At initial state 0 let U=U_0, V=V_0. If U+V>0 (actual compatible incumbent guarantees it), the exact posterior under the declared legal prefix-payload prior is:
    P(operator outputs w on C_* | ALL exact TRAIN pairs) = U/(U+V).
Alternative probability V/(U+V). Z0 cancels. If V=0, every compatible legal finite program agrees (each code has positive mass), so this is also robust consensus **within this local hypothesis class**; if V>0, the numerical probability requires the explicit code prior and is not a statement about an unknown actual target law. A minimum alternative code length/gap alone cannot yield this posterior: there can be many aliases or distinct alternatives. The physical SLB1 header/varint payload length/byte padding are not part of this prefix-payload prior; its posterior must not be equated to byte-MDL or to a universal logical correctness guarantee. Conditioning on a supplied full grammar with shared learned child semantics would need joint program/parse priors and complete constraints, not independent local posteriors.

## Resource refusal and optional valid intervals

Worst-case state product and atom signature table can be huge, and exact Fraction bit growth is charged. Caps may return unresolved; do not normalize the retained atom subset and present it as the full model. If an actual global atom subset of total legal atom mass A_known<=A is completely solved, its agree/alt masses U_k,V_k are genuine submasses. Missing compatible mass <= all legal complete program mass containing any omitted atom:
    R = s/(1-A) - s/(1-A_known).
This is exact for the unconditioned syntactic prior difference (possibly loose for compatibility). For U_k+V_k+R>0, the posterior agree interval
    [ U_k/(U_k+V_k+R), (U_k+R)/(U_k+V_k+R) ]
is safe by assigning all missing mass to the adverse/favorable class respectively. This optional argument requires that A_known really counts a fixed globally retained atom subset with its full code weights (not merely state-specific truncation without accounting). More general state caps can use disjoint first-unresolved-prefix mass plus remaining complete-code bound, or simply return unresolved. No fictitious confidence, no uncharged preparation.

The framed byte-wire prior can separately be handled by conditioning on exact payload length with physical padding and a valid tail bound, but root selected the simpler exact prefix-bit prior here. No claim of source/data acquisition or empirical posterior validity.
