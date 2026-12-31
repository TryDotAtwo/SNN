# Exact shared discrete replacement in arbitrary finite latent factor graphs

## Decision and scope

A single low-bit edit can simultaneously change many local normalized factors and the latent path posterior. Exact score change is not in general obtained by adding one-use changes or substituting the baseline mean event count. The preceding renewal positive polynomial works when a parameter enters local factors polynomially. A wider architecture uses normalized dyadic weights with latent-condition-dependent partition denominators, or even arbitrary finite categorical substitutions. Here the native object is the observed evidence/partition graph, not a neural layer.

Compare three exact execution mechanisms: (a) compile positive univariate rational separator messages when a shared weight is dyadic and denominator signatures repeat; (b) avoid that compiler if it is too expensive, use min/max log-elasticity elimination to certify monotone candidate intervals, else exact scalar replay; (c) arbitrary finite replacements (including changing support) with candidate-equivalence partitions and dense vector fallback. Select the best finite candidate with actual model-code price, under a supplied feasible-resource rule. This advances the general repeated-use training problem without assuming that all edits are affine or that one-coordinate continuous log likelihood is concave.

Established foundations, not novelty claims: [Kimmig, Van den Broeck and De Raedt, Algebraic Model Counting](https://arxiv.org/abs/1211.4475), [Darwiche, variable elimination in Bayesian networks](https://faculty.ist.psu.edu/vhonavar/Courses/dsmethods/bn2-darwiche.pdf), [Kjærulff and van der Gaag, Making Sensitivity Analysis Computationally Efficient](https://arxiv.org/abs/1301.3868), and [Kimmig et al., Efficient Knowledge Compilation Beyond Weighted Model Counting](https://arxiv.org/abs/2205.07496). Sum-product elimination, polynomial evaluation, weighted model counting, and sensitivity functions are known. The useful constructive mechanism here specializes exact elimination to tied local **partition-normalized** factors, factors signatures rather than multiplying duplicate denominators, and chooses exact finite optimum using signed derivative structure or candidate-equivalence compression. No claims of novel general semiring theory or empirical LLM superiority.

No corpus or paid resources. No earlier evaluations reopened. All examples below are finite mathematical controls. Full deployment cost depends on graph generation and coefficients, not just elimination count.

## 1. Factor-graph contract

Let the edited shared integer weight be e with x=2^e>0. More generally x may be any positive rational. A local proper weighted categorical row has alternatives with fixed nonnegative coefficients c_i and integer slopes s_i:

    p(A | context,x) = sum_{i in A} c_i x^{s_i} / sum_i c_i x^{s_i}.

At least one supported alternative; A is a group of distinct alternatives. Subtract the minimum supported slope from every s_i. This exact row gauge leaves only nonnegative powers of x and does not change the conditional law. Normalize each positive denominator polynomial by its first nonzero coefficient, absorbing the scalar into the numerator. A signature is the resulting exact polynomial, not a floating-point hash or a raw context label.

Use an arbitrary finite latent factor graph with declared variable domains and nonnegative rational local factors, each represented by a positive-coefficient polynomial divided by a product of positive-coefficient denominator signatures. Signed original slopes in unnormalized factors are representable by a monomial denominator. An impossible local assignment is exact zero. For x>0 all supported positive-coefficient factors are strictly positive, hence latent support is constant across this algebraic family. Changing the architecture/routing/latent state graph needs the actual union semantics or a recompiled graph. No approximation by a baseline top-path. The code uses exact Fraction arithmetic; no floating-point equality, probability cutoff or assumed provider normalization.

For an evidence query let Z_e(x) be sum of the nonnegative product of all factors over all legal latent assignments once. A directed graph of locally normalized CPTs with topological semantics has observed-path likelihood Z_e. An unnormalized globally normalized factor graph requires Z_e/Z_all. More generally known nonnegative query masses and strictly positive partition queries can form an objective product with positive or negative integral multiplicities. This covers repeated reset-doc likelihoods, structural numerator/denominator partitions and conditional likelihoods. The graph constructor deliberately does not assert that arbitrary supplied local tables define a causal language model; that is the caller's semantic responsibility.

## 2. Exact symbolic separator algebra

Every message is represented as

    R(x) = P(x) / product_s D_s(x)^{m_s},

where P is zero or a positive sparse polynomial. Denominator D_s signatures are positive polynomials, exponents nonnegative integers. Remove zero messages. For multiplication, multiply P values and add signature exponents. For addition of R1 and R2, use the common denominator with exponent m_s=max(m1_s,m2_s); multiply each numerator only by missing signature factors, then add. For two identical denominators there is no new denominator power. A cheap exact whole-factor cancellation is permitted if the numerator is a scalar times one denominator signature. This does not rely on polynomial factorization or a heuristic division. All intermediate numerator coefficients remain nonnegative. Power and rational-cell caches reuse identical polynomial operations.

The algebra is exact by ordinary rational identities and distributivity. In variable elimination, a message represents the sum over all eliminated assignments conditioned on remaining separator values. Multiplication combines disjoint eliminated assignment choices; subsequent summation marginalizes the next variable. Induction yields the full partition/evidence mass for **all** x simultaneously, not a local Taylor approximation.

Useful structural bound: ignoring algebraic cancellation, the exponent of each signature in an intermediate cell is the maximum count of that signature over *all its nonzero complete partial paths*. At products of messages with disjoint internal assignments conditional on fixed separator values maxima add; at alternatives maxima take max. Zero support paths are ignored. After exact cancellation actual exponent can be smaller. Thus a common normalizer at every use never costs a different denominator for every latent alternative. When normalized rows share a signature across latent contexts, the common denominator powers are simply the repeated-use counts, not the number of paths. The maximum degree of a materialized numerator after lifting every term to the componentwise max denominator is bounded by the maximum, over nonzero contributing paths, of

    deg(numerator_path) + sum_s (max_count_s - path_count_s) deg(D_s).

This bound follows termwise and is independent of cancellations; it can still be large from many distinct contextual denominators.

**Why there is no universal small-degree compiler just from number of repeated uses.** Take one hidden categorical choice j of K equally probable states. Each state uses exactly one normalized binary factor with observed probability 1/(1+c_j x), c_j distinct positive. Marginal evidence

    Z(x)=(1/K) sum_j 1/(1+c_j x).

The reduced denominator must contain all K distinct linear factors. At pole x=-1/c_i the lifted numerator has only the i term remaining, product of all other nonzero factors, so no cancellation. This is K-degree denominator despite one edited normalized occurrence per latent path and a simple one-variable graph. The claim is about polynomial/rational denominator degree, not an obstruction to every implicit or interval algorithm. More generally exact marginal inference is already hard in unrestricted discrete factor graphs at a single parameter; repeated edits do not remove separator costs.

## 3. Shared logarithmic derivative: degree independent of multiplicity

After exact symbolic queries, factor every positive numerator/denominator polynomial into first coefficient, positive monomial x^l and a canonical polynomial with constant term 1. Group exact identical factors and cancel signed multiplicities across numerator and denominator. The positive total likelihood can be written

    L(x) = C x^E product_{i=1}^J F_i(x)^{w_i},

with C>0, integer E and signed nonzero integer w_i, distinct F_i positive-coefficient normalized polynomials. Identical documents/queries do not duplicate F. Integer powers are represented in the project's existing exact power-score comparator with directed log intervals and exact integer fallback. A numerator graph identically zero makes all candidate scores zero; a zero divisor graph is not a valid law. No log differentiation through zero. Real code lengths enter each finite candidate as factor 2^{-bits}.

For any positive polynomial F, define

    mu_F(x)=x F'(x)/F(x) = E_{k~a_k x^k/F(x)}[k].

Its derivative with respect to log x equals variance of k, so mu is nondecreasing. Hence exact inexpensive enclosing interval for the log elasticity L is

    d log L/d log x = E + sum_i w_i mu_i(x).

For x in [l,h], positive w contributes [w mu(l),w mu(h)], negative w reverses endpoints. If lower >=0 choose highest x, if upper <=0 choose lowest x. This certifies monotonicity without evaluating every grid point; equality/ties need not have a common ordering.

Otherwise use the signed numerator with strictly positive denominator

    H(x)= E product_i F_i(x)
          + sum_i w_i x F'_i(x) product_{j!=i} F_j(x).

Exact derivative sign is sign H. Construct via balanced product tree of pairs (P,W), combining (P_A P_B, W_A P_B+W_B P_A), where leaf W=w_i xF'_i. Degree **at most sum_i deg F_i**. Multiplicity w_i changes signed integer coefficients, not degree. This can avoid the degree proportional to all repeated document uses that arises by expanding the whole likelihood. Extra positive monomial factor in H can be divided out exactly for root signs.

### Exact finite optimum using interval root variation

For interval l<h positive, map x=l+(h-l)t. Convert H on t∈[0,1] to degree-d Bernstein coefficients b_i. Equivalently substituting t=u/(1+u) and multiplying by positive (1+u)^d gives polynomial with power coefficients binom(d,i)b_i. Descartes sign variation counts an upper bound on positive roots **with multiplicity**, i.e. roots in the *open* interval. Discard zero coefficients; first/last nonzero coefficient signs are derivative signs near corresponding endpoints. H≡0 means all scores on that interval constant. For nonzero H:

* Zero variation ⇒ no interior roots, one derivative sign, endpoint optimum.
* One variation ⇒ opposite endpoint-near signs and exactly one interior simple crossing. If negative to positive, a valley, maximum at one of the two endpoints. If positive to negative, strict increase followed by strict decrease; sorted discrete candidate values form a unimodal sequence, with at most one uncertain comparison across the turning point. Exact adjacent-score binary search selects a discrete maximum even on nonuniform grid.
* More than one variation ⇒ split candidate grid intervals or direct exact scan. No assumption of global concavity, no missing endpoints or singularity for positive x.

With variable actual code bits, group only equal-price candidates for this proof: compare continuous likelihood on their hull, then apply common code price. Other price groups solved separately, and exact overall best retained. This handles sparse allowed replacements and true finite price changes rather than applying continuous local greedy to an arbitrary codec. Refuse coefficient expansions beyond declared structural operation budget, use exact finite scan of unresolved candidates. No unsupported winner if interval analysis inconclusive.

## 4. Exact monotonicity certificates without polynomial compilation

When the common denominator compiler is too costly, it is unnecessary even for many of its monotonicity decisions. For each positive local assignment factor R=P/product D_s^{m_s}, the elasticity

    e_R(x)=mu_P(x)-sum_s m_s mu_D_s(x)

has endpoint interval by the same monotone-mean argument. A nonzero latent path elasticity is sum of its local elasticities. For every separator assignment, use semiring pairs (lower,upper): multiplication adds pairs, addition selects min(lower), max(upper), impossible path has no pair. Run the same variable elimination on local interval factors. This gives lower and upper across *all* feasible paths and all x∈[l,h], with min/max over actual shared separator variables rather than independent unrelated local states.

Because log derivative of a positive sum is probability-weighted mean of log derivatives of its summands, these path extrema enclose log elasticity of Z(x). For a conditional ratio/product of query masses add signed interval values, reversing negative weights. This may be loose, but cannot certify a false sign. It uses only exact endpoint evaluations of local polynomial factors and standard min/max-sum separator width; no high-degree numerator or latent posterior expansion. Positive-x support is fixed, so if no path exists for an evidence numerator all candidate scores are zero, and if none exists for a partition divisor then the supplied family is not valid.

If sign known on interval, replay only winning endpoint exactly; if not, split. Work budget derived from structural scalar grid estimate, after refusal replay all remaining candidates. Forced scalar mode provides fair exact comparator. This resolves the degree obstruction in §2 on its actual K-branch example: all branch probabilities decrease with x, so exact min/max bound certifies the best of 65 dyadic candidates using only one scalar VE. A large denominator was not itself a reason to stop.

## 5. Exact arbitrary finite replacements, beyond a positive rational curve

If replacements change support at some grid points, use arbitrary finite proper rational local entries without falsely interpolating a fixed positive polynomial family. Fix a finite candidate set of D allowed indices and a common **semantic union** factor graph; absent local factors can use unity and impossible assignments zero if that union truly preserves each candidate's model. If such a union is unavailable, exact candidate-specific reconstruction/replay is necessary.

For any separator cell let v_j be its exact value for edit candidate j. Represent this vector as disjoint bitsets of candidate indices grouped by **equal exact rational value**. On product or sum of two messages, intersect their class bitsets; on each nonempty intersection both operands have one value, so compute a single scalar arithmetic result, merge equal-result classes. Disjoint bitsets cover the active candidate set exactly. This is the pointwise product semiring of D copies of the nonnegative rational semiring, with a lossless adaptive quotient. Sum-product variable elimination therefore computes the full marginal per candidate, including simultaneous changes to every occurrence of the edited parameter. Classes may coarsen *after* marginalizing hidden states even when leaves differ.

For two compressed encodings with c_A,c_B classes, use intersection route only if c_A*c_B <= D (pair checks do not exceed direct number of scalar vector operations); otherwise decode as needed, compute dense vector and regroup. Dense no-compression fallback handles adversarial distinct values. This is a conservative structural selector, accounting for separate bitset checks, scalar ops, encode/decode entries; not a universal cost oracle. A D-bit mask operation has machine-word/limb cost growing with D. Arbitrary substitutes can yield D distinct values at most, hence no uniform compression theorem. An arbitrary black-box finite table may require inspecting every candidate to know its exact best; no general lower complexity bound bypassed.

At final objective use exact signature of all graph mass values for each active candidate, group equal signatures across candidate indices, and retain the cheapest *actual* code member in each signature. Compare one exact score per class; this avoids repeated comparisons even if the common graph table is highly nonlinear. A candidate with zero partition denominator is excluded as an invalid law, not counted as a valid zero-likelihood candidate; zero numerator with positive denominator remains eligible and has zero score. The caller supplies all actual resource feasibility. Allowed subset is compressed before message arithmetic; source finite table entries for all candidate columns are still supplied and must be charged when generated.

## 6. Actual cost boundaries and reference

All three methods have a finite exact reference and cannot universally beat ordinary replay. Graph schedule uses greedy minimum union-bag assignment count with actual domain sizes; treewidth/graph sparsity can dominate. A bag of variables B has product of domain sizes operation cells; messages require separator tables and temporary factors. The symbolic method stores positive sparse polynomials and signature counters, with multiplication work bounded by pairs of terms plus addition, power/hash caches and lifted deficits. For derivative transform degree d, dense exact affine power-to-Bernstein work O(d²) and coefficient/limb memory. Its degree depends on distinct factors; compiler also accounts path-dependent signatures. The uncompiled method uses ordinary table-width path bounds with local endpoint rational eval and scalar replay where needed. The arbitrary finite method may store D distinct rational values per cell; pair tests c_A*c_B, nonempty intersections ≤D, dense O(D) per cell plus encode/decode and actual bitset width.

Structural budgets are chosen from direct replay scheduled scalar operation/leaf-term estimate. Symbolic coefficient work and interval analysis each refuse before exceeding their respective declared abstract operation count; any spent work remains in ledger, then exact scalar fallback. This is a heuristic representation chooser **not** a wall-clock/memory certificate: hashing, scheduling, cache live storage, source factor generation, big integer powers/limbs, rational arithmetic and exact power-product comparator can dominate. Peak live *table entries* do not bound physical memory; source table entries, Rational memo cache, polynomial powers, eval/mean cache and bitsets are additional live state. Actual code price supplied by caller includes deployment representation; no arbitrary scalarization of runtime/VRAM, no false paid-GPU claim. This reference does not optimize VE order globally, does not provide a physical cap or guarantee better asymptotic work in an arbitrary graph, and does not rebuild candidate-dependent routes silently. A hard wall/resource stop that cannot afford the exact fallback must return unresolved rather than claim its current winner global. Training architecture selection across multiple simultaneous coordinates remains a different higher-level search.

Files:
* `shared_rat_graph.py` = `pretrain_shared_replacement_graph.py`: exact positive rational normalizer algebra, sparse polynomials, graph schedule and numeric reference, path interval semiring.
* `shared_rat_opt.py` = `pretrain_shared_replacement_opt.py`: exact priced likelihood factors, derivative product and interval variation, adaptive interval/ordinary replay and finite optimum.
* `shared_rat_test.py` = `pretrain_shared_replacement_test.py`: independent literal assignment and derivative controls.
* `shared_rat_finite.py` = `pretrain_shared_replacement_finite.py`: arbitrary finite equivalent-candidate partition semiring with dense fallback.
* `shared_rat_finite_test.py` = `pretrain_shared_replacement_finite_test.py`: independent arbitrary finite graph/support/price controls.
* Dependencies `mixture_power.py` = previous `pretrain_program_mixture_power.py`, and existing exact QRNN comparator module `qrnn.py` = `pretrain_experiments_quant_recurrent_20261231.py`.
* Run the two test scripts with Python and these modules available. No datasets.

## 7. Verified finite results and honest negative/positive interpretation

Normalized rational graph family: 700 literal latent partition/marginal scores, 700 independent exact path derivative enclosure checks, 70 normalized row-group checks, 70 partition-normalized exact finite optima, 70 uncompiled interval optimum checks, 100 variable-price grid optimum checks and 100 forced analysis fallback optima. Exact degree13 obstruction from one active normalized use/path and 13 hidden contexts; forced refusal of its symbolic compilation gives best of 65 dyadic replacements with just one scalar graph replay. Synthetic binomial evidence controls: one-root peak selects exact best from 39 dyadic values at 8 distinct score calls (rather than39), valley optimum2 endpoints, repeated multiplicity1,000,003 leaves derivative degree1, and a multiroot case required splitting. Random tests used 111 monotone and 92 one-root certificates. Not a claim of all these cases changing the deployed model.

One manufactured normalized binary hidden chain: 10 latent sites, shared two denominator signatures with powers9 and10, 33 actual dyadic grid values and variable code bits. Symbolic compiler 38 elimination cells/552 coefficient work vs scalar replay1254 elimination cells and 4983 scalar sum/mul operations, plus actual symbolic search and fallback score eval; coefficient op counts are not scalar arithmetic equivalence. Final exact optimum same, x=1. Single scoped CPU timings 0.01966 s compilation+search vs 0.04729 s scalar exact replay (about2.4×); common graph input construction/scheduling excluded. Derivative expansion refused after cap and scored all33 compiled ratios. Force refusal of compiler used uncompiled path certificates and 13 scalar replays, with bound work2013; same exact winner. This is a small reference, not general model training acceleration or a GPU measurement.

Arbitrary finite family: 1276 exact literal marginal comparisons with support-changing candidate entries; 69 priced conditional-optimum checks, including 29 candidate invalid zero partitions excluded; dense 33-candidate fallback and explicit zero-partition control. One manufactured hidden chain n7, 256 arbitrary replacement coordinates with four exact local regimes: 242 partition value operations, 812 bitset pair tests, 768 source-vector encode entries+256 output decode entries, 26 elimination cells, 4 objective classes vs scalar 26368 value ops, 6656 elimination cells and the same final 4 comparisons. 0.01735 s vs 0.08033 s (4.63×) in one scoped CPU call, common fully materialized tables/schedule excluded. This tests lossless reuse given repeating exact finite replacement behavior. Candidate generation still cost-bearing and potentially dominant.

All measurements are recorded differential controls in check JSON; not cross-distribution quality, natural pretraining speed, or evidence that a particular low-bit architecture is expressive. A meaningful next project integration requires actual repeated candidate normalization signatures/quotient sizes at a true model's bottleneck and compare full graph compiler+evaluation+checkpoint/accepted edit price. No further contrived family sweeps.
