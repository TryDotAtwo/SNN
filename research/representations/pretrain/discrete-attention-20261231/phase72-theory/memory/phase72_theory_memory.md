# Proper recursive semantic memory: resource moments, likelihood hardness, and finite algebra abstractions

## Scope

This note studies a generative symbolic memory/operator architecture where recursive syntax, semantic operations and final byte emissions have one proper probabilistic law. We distinguish (i) existence and expected physical resource cost of generation, (ii) exact marginal likelihood of observed bytes over latent derivations, and (iii) use of finite exact or certified approximate semantic representations. Small executable controls verify the mathematics; they are not language-quality or hardware-throughput experiments. No natural corpus is used.

Relevant established methods: [Goodman, Semiring Parsing (1999)](https://aclanthology.org/J99-4004/), [Larsen and Skou, Bisimulation through Probabilistic Testing (1991)](https://doi.org/10.1016/0890-5401(91)90030-6), [Cousot and Cousot, Abstract Interpretation (1977)](https://www.di.ens.fr/~cousot/COUSOTpapers/POPL77.shtml). The contribution below combines typed semantic operator learning with exact positive likelihood bounds, preserving shared latent identities and explicit resource contracts.

## 1. Proper recursion does not certify semantic physical cost

Consider finitely many call types and rule prototypes. A rule emits a nonempty literal syntax token, samples an ordered finite list of distinct child slots, and applies a total semantic operation to their values. A repeated argument refers to its original sampled slot, not a redraw. A causal router may choose normalized rule probabilities based on the already visible syntax. Syntax is emitted before one complete canonical semantic result. Rule-row probabilities are independent of hidden semantic values given the visible history; unrestricted semantic-dependent routers require a different state model.

Let a common positive vector h satisfy
```
h_A >= 1 + E[sum child slots h_type | A, prototype]
```
for every reachable type and every allowed prototype. Pending-call sum h decreases by at least one in conditional expectation per processed invocation, even under adaptive prototype choice. Stopping the drift argument after N calls gives E[min(T,N)] ≤ initial h. Monotone convergence proves T finite almost surely and finite mean T. For finite code and bounded rule arity, syntax byte length is bounded by a constant times T. Exact entropy per fixed finite categorical row is bounded (implementation of exact random draws has separately charged arithmetic and entropy retry cost). This does not bound result size or evaluation work.

For integer polynomial operation F_r, let ell_r = bitlength(sum |coefficient|) and d_ri be its maximum exponent of input slot i. The magnitude width B(v)=bitlength(|v|) obeys
```
B(F_r(v)) <= ell_r + sum_i d_ri B(v_i).
```
Triangle inequality and |v_i|<2^B(v_i) prove the bound (zero polynomial treated separately). Repeated powers reuse a value and amplify its width; they are not independent copies. Thus the actual output-width expectation needs a different positive matrix from the syntax-call matrix. All intermediate registers of the sparse binary-power polynomial plan can be bounded separately by an analogous envelope; a bound on final numeral width alone is not a wall-time or peak-memory guarantee.

For stationary normalized rules, a nonnegative linear recursive reward X satisfies X_A = c_r + Σ_i g_ri X_{B_ri}, with independent distinct child draws. Define M_k[A,B] = Σ_r p_r Σ_{i:B_ri=B} g_ri^k. M_0 counts every sampled child even if g=0. The exact first moment μ and second moment ν, when finite, satisfy
```
μ = b_1 + M_1 μ,  b_1,A = Σ_r p_r c_r
ν = b_2 + M_2 ν,
b_2,A = Σ_r p_r [ c_r² + 2 c_r Σ_i g_i μ_{B_i}
                  + 2 Σ_{i<j} g_i g_j μ_{B_i} μ_{B_j} ].
```
A nonnegative matrix M with (I−M)h=1, h>0, has spectral radius <1 (positive weighted maximum norm). The monotone truncated-tree recurrence converges to the finite positive resolvent, giving exact moments for the declared linear reward, or upper bounds for a dominated nonlinear resource. For adapted routers, use common positive supersolutions over the allowed rows; cross-slot products need a sequential conditional-tower bound, not stationary unconditional independence. Failing a sufficient positive certificate is not in general proof of divergence.

**General obstruction.** A unary recursive rule with probability p<1 repeatedly squares a terminal value 2. Syntax has finite expected call count 1/(1−p), yet a tree with L unary calls emits a binary numeral of width 2^L+1. Expected width is infinite for p≥1/2, despite finite expected syntax length and bounded categorical entropy per invocation. This is intrinsic if the contract requires the full positional numeral; it is not a lower bound on a compact symbolic recipe for the number. A direct exact generator must either accept that cost or use an explicit resource-conditioned/deferred or certified approximate law, not silently discard expensive sampled branches.

One previously fixed source-only syntax law has leaf309/617, binary106/617, unary202/617, leaf value2, binary multiply. Unary identity vs square leaves syntax proper with exact E calls617/203. On positive powers of two, log2(value) is exactly the linear reward (leaf toll1, binary gains1,1, unary gain1 or2). For identity, mean width512/203 and second moment66808142/8365427. For square, mean width310 but M_2=1020/617 and positive forcing imply infinite second moment. This is a property of the full proper law, not an empirical estimate from sampled long trajectories.

## 2. Exact raw marginal scoring is #P-hard even for one fixed small proper grammar

Counting subset-sum is #P-complete; see [Theorem 4, Counting feasible solutions of the traveling salesman problem with pickups and deliveries is #P-complete](https://www.sciencedirect.com/science/article/pii/S0166218X09000857). A reduction uses one FIXED proper grammar with only affine integer operations and nonempty raw syntax tokens:
- A: emit '+' then B,A (probability1/2, return b+a), or '!' (1/2, return0).
- B: emit '*' then N, two hidden rules each probability1/2, return n or 0 respectively.
- N: emit '0' then N, '1' then N, or '.' terminal (probability1/3 each); return 2n, 2n+1, or 0. This interprets source coefficient bytes least significant digit first.
- Start A and append 'Z' plus canonical binary numeral of the resulting nonnegative sum.

The common expected-call vector h_N=3,h_B=4,h_A=6 verifies properness. For indexed positive integer weights a_1,...,a_n, form the raw syntax concatenating '+*', reversed binary digits of a_i, '.' for each i, followed by '!Z' and the target y in canonical binary. Syntax segmentation is unique; each of 2^n hidden B include/exclude choices has the same probability. Therefore
```
P(whole raw document)
 = #{indexed subsets summing to y}
   × 2^(-2n-1) × 3^(-Σ_i (digit_length(a_i)+1)).
```
The inverse scaling factor has polynomial input bit length. Exact raw probability under this single fixed CP is #P-hard, and positivity is NP-hard. No ambiguity in where syntax tokens occur is required: latent semantics alone causes the obstruction. It does not imply that all instances are hard, nor rule out alternative learned architectures or certified approximations. Small residue/state projections are structured relaxations rather than universally cheap exact scoring.

## 3. Finite semantic quotients and coupled bounds

For a typed semantic value domain V_A and finite quotient q_A, a deterministic operation commutes with q if applying it before or after quotient gives the same output class. For stochastic operations this is **strong lumpability**: the probability of each output class depends only on the input classes, not concrete representative choices. Every declared output/readout event probability must also be constant on its class for exact observable equivalence. Then a typed positive inside chart can store class masses, and induction gives the exact raw event law. Shared sampled slots are still shared; independent slots and latent path alternatives are not conflated.

For example, integer polynomial +,* and constants commute with modulo m. A complete finite residue chart over a parse forest computes the exact pushforward of the SAME latent tree distribution. Let C be exact syntax mass (scalar chart); retain a known positive map K of concrete values or residues, possibly incomplete due to resource caps. Unknown mass is u=C−Σ K≥0. Exact target y gives lower K[y], upper K[y]+u. Modulo m gives upper K[y mod m]+u; lower zero unless the residue and certified magnitude bound force exact equality. E.g. if |v|<2^B and m≥2^(max(B,bitlength|y|)+1), then v≡y mod m implies v=y. Intersect separately certified event intervals using max lower/min upper. Do not multiply separate residue hit probabilities: coprime moduli do not make the latent tree choices independent. Joint modulus lcm(m_1,...,m_k) exactly computes conjunction on the same forest.

All compatible syntax-completion positions in a complete raw document are separate latent events, even with overlapping marker/token spellings. Sum their bounds. A censored prefix may also still be inside syntax; a proper scalar prefix chart integrates unobserved continuation mass exactly. An arbitrary positional numeral prefix does not automatically define a residue filter. Exact integer fallback is finite for a finite observed complete syntax span but potentially exponentially expensive. Resource refusals must remain unknown, not zero.

### General noncongruent case

A finite abstraction need not be an exact congruence to give valid likelihood bounds. Use a nonempty set S of possible abstract classes for each actual sampled value, not a chosen uniform state. Given one set per distinct sampled argument slot, let p_v(z) denote the true probability of output class z for a compatible concrete tuple v (enforce equal values for aliased uses). Define
```
m_z = min_v p_v(z),
δ = 1 − Σ_z m_z,
U = { z : there exists v with p_v(z) > m_z }.
```
Emit singleton class set {z} with probability m_z and residual set U with probability δ. For each concrete input tuple, m is a componentwise subkernel of its true projected output row. Choose these common branches from the concrete law and couple every remaining concrete outcome to U. The abstract row is proper, input-representative-independent inside the asserted argument sets, and its realized set contains the real output class almost surely. m is the largest universally shared singleton subkernel componentwise, not an optimum over all possible set-state kernels. When all possible output rows agree, δ=0; no unnecessary uncertainty. For deterministic operators all disagreement goes to one supported uncertainty set.

For any conditional readout probability f(v)∈[0,1], define lower min f and upper max f over the concrete preimage of an abstract set. Coupling and nonnegative integration prove the whole-event likelihood lies between the resulting two positive weighted sums. With binary target these are contained/intersects bounds; the residual set has no assumed probability distribution over members. Separate views may be intersected, not multiplied. For infinite carriers these statements require a proved sound subkernel and support bound; finite samples alone cannot certify them. The implementation uses complete finite tables.

### Common operation-learning circuit and exact representation

For finite typed tables, the coarsest common strong congruence refining all declared readouts for every offered bank candidate follows by iterative partition refinement. Split each typed block by its one-hole context signatures: for each candidate operation, each input coordinate, every concrete tuple of its other inputs, compute result masses into current output blocks. Stable signatures imply full blockwise row equality by replacing one input at a time. Every valid joint congruence refining readouts must refine every iterate (sum its equal finer output block masses into current blocks), so the stable partition is coarsest within this contract. This does not claim arbitrary low-rank/signed model minimization. Complete table check allows a portable reduced operator bank with exact law. Capped refinement is not asserted coarsest or exact.

A finite packed derivation forest is a DAG of typed cells, weighted disjoint hyperedges, and root readouts. Distinct sampled slots are conditionally independent given the fixed observed causal source and any shared latent world. A repeated operand reference aliases one slot; crossing aliases across cells must be lifted as joint state or conditioned on the actual joint world with prior charged once. Distinct graph paths are not assumed independent. This is a trusted source/parser contract, not inferred from distinct paths. Root alternative masses are disjoint latent choices. For recursive/cyclic graphs a certified finite expansion or absorbing elimination must precede this acyclic compiler.

Use set-state inside maps with the coupled proper row above, or exact singleton maps under a congruence. An unaffordable edge can route its entire scalar mass to the full output set, not lose it; row refusal does the same. Thus positive event-normalization roots stay exact and future ops can recover common resolved output even from uncertain input. If circuit admission itself fails, refuse, use direct scalar bounds, or concrete exact fallback. Compile one positive arithmetic DAG over union support of offered models, where tied weights and effective abstract lane probabilities are fixed to one complete candidate valuation. Changed leaves propagate through their full ancestor cone, including zero-support birth; repeated operands contribute correct multiplicity in reverse accumulation. A derivative of the effective min/union row is not automatically a derivative of the concrete parameterization. Direct candidate replay remains authoritative.

For a finite model menu with actual checkpoint bytes w, raw event multiplicities n_e, and certified probability intervals, compare
```
2^(-8|w|) × product_e lower_e^n_e
   versus competing
2^(-8|w'|) × product_e upper'_e^n_e.
```
Positive lower beating all upper (including a declared tie policy) certifies the attained menu optimum. Otherwise unresolved or exact fallback. Shared external CP cost cancels only if actually common; any differing parser/model/source cost must be included. No per-event model splice, no hidden label-conditioned generation, no universal optimization or speed guarantee.

## 4. Reproducible standalone source controls

`phase72_memory.py` requires only Python standard library. It provides exact rational resource moment checks for stationary linear rewards, the fixed-grammar complete raw scorer with optional modular upper, finite stochastic operation bank and canonical wire, common congruence/refinement, coupled abstract kernel, typed forest direct fallback, positive union circuit and exact finite-menu interval cost comparator. It intentionally does NOT implement arbitrary recursive raw parsing or certify an externally supplied source forest; these are separate model contracts. 
Run `python -B phase72_memory_control.py`. One independent proof-witness count checks indexed weights1,2,2 and target3: exact raw mass 1/419904; modulus2 upper 1/209952, refusal keeps [0,1/104976]. The stationary resource check reproduces the moments stated in §1.

One endpoint relation/path source-only unit compares two stochastic operation banks. Type0 has 2 public relation classes, each with2 irrelevant tags; type1 has4 genuine private identity values; type2 is binary endpoint condition. Candidate variation changes public path composition probabilities, identity-condition row, and disjoint two/three-step path mixture prior. Direct exact event probabilities: [["5/12","1","1/4"],["29/64","3/4","3/8"]] for path mixture, repeated alias of one sampled edge, and two independent sampled edge slots, respectively. Coarse partition [2,1,2] preserves alias exactly, but the last event is [0,1] or [1/4,3/4]. Stable common partition [2,4,2] preserves all three exactly; identity-sensitive values cannot merge. Actual canonical model bank sizes 204/268 bytes become 80/140 bytes under exact quotient, excluding common upstream source/forest code. This is physical operator-bank compression on the declared observable interface, not whole-language-model compression. The actual union exact edit redoes all67 scalar operations, no update speed win; direct tuples54 per arm. Full cap refusal [0,1] retains exact total mass. Same-law readout and exact finite-menu price checks pass.

Resource ledger includes actual bank wire and named chart/row/operation counts; Python object storage, rational arithmetic limb costs, preparation, input-derived forest and source model remain separately charged. A cap on named records is not a hard total RSS or wall-time bound. An exact fallback can exceed these resources and must defer explicitly rather than change semantics. The included verification is a small correctness unit only; it is not a CPU/GPU performance claim, natural-language fit, or semantic transfer evaluation.
