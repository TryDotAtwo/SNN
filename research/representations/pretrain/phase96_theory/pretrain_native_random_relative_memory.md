# Exact randomized relative memory: one-shot denominator classification

## Problem, scope, and result

The earlier rational finite-Hankel theorem concerns exact
deterministic stored information (or randomized state with the exact
full numerical output vector on every path). It does not exclude
random-state encodings that reproduce only one requested sample
marginal. The distinction matters for low-bit inference.

Fix a finite nonnegative rational realization

    w(q,k,d) = r_q P^d u_k ≥ 0,       d=0,1,...

with a finite key set K, finite query set Q, at least two categorical
value labels V, and a strictly positive total fixed prior vector
a_q(v)≥0 for every query. A write at time i supplies an arbitrary
key k_i and value v_i, both selected from the finite sets. All
ticks age every old contribution by one. The normalized output
after T writes is

    p_q(v | h) =
      [a_q(v) + sum_{i=1}^T w(q,k_i,T-i) 1[v_i=v]]
      / [sum_v a_q(v) + sum_{i=1}^T w(q,k_i,T-i)].

No hidden external raw replay, history-dependent scheduler information,
persistent shared random seed, or unlimited-precision real-valued
stored variable is free. Fresh independent fair entropy is allowed.
A randomized machine with B(T) stored physical bits has at most
2^(B(T)+1) possible variable-length states at any cut of length≤T
(or 2^B padded states), including all private information on which
future behavior depends. Its transition/control may depend on the
public clock and current write/query. Full vector, exact one-shot
marginal, repeated conditional samples, and arbitrary downstream
nonlinear use are different contracts.

**Theorem (new one-shot classification, fixed realization).** Choose
a reference key k0. For each q,k, let δ_{q,k}(d)=w(q,k,d)-w(q,k0,d)
and let p_{q,k}(X) be its minimal monic rational recurrence polynomial
(1 for zero sequence). Call a recurrence good when its nonzero roots
are roots of unity, counted with arbitrary multiplicity, all
remaining roots zero. Equivalently p is a monic integer polynomial
dividing X^e (X^L-1)^m for some finite e,L,m.

1. If any δ is bad, every exact one-shot **marginal** randomized
   streaming sampler for all admissible histories requires Ω(T)
   physical bits in the worst case even though its output is just
   one sampled value, not a full probability vector. This is a
   lower bound on any such causal randomized state, not on a
   particular arithmetic representation.
2. If all δ are good, an exact one-shot sampler exists with
   O(log(T+2)) physical mathematical bits of state and arithmetic
   working storage at fixed model/alphabet, and polynomial expected
   work. The actual finite realization can be compiled without
   fitting. A fixed independently budgeted number L_read of
   conditional reads can use independent disposable copies, with
   O(log T + L_read) bits for fixed alphabet/model (shared exact
   corrections and working arithmetic). Only finite read budget
   is claimed.
3. This upper does not in general extend to repeated conditional
   reads of one stochastic state or full deterministic normalized
   output. In particular a key-independent bad absolute kernel can
   admit the logarithmic one-shot sampler while the full exact
   vector and arbitrarily many conditionally correct repeated reads
   require Ω(T). Nilpotent and other simpler cases may admit less
   than logarithmic memory. No universal Θ(log T) lower in the
   good-difference class.

The lower uses key choices and values independently selectable as
declared. If the actual application constrains them to a smaller
causally reachable language, the distinguishing cut must be available
on that language; no lower for a restricted source follows
automatically. No general result claimed for irrational weights,
unbounded value alphabets, arbitrary semantic query functions, or
time-limited exact randomness. The abstract class is finite
categorical readout, not an assertion that stochastic replacement
preserves arbitrary Transformer activations.

### Prior work

Constructive ingredients are classical: weighted reservoir sampling,
finite automata rank methods, and positive Markov bridges. Consulted
primary sources include Vitter, *Random Sampling with a Reservoir*
(1985), https://ittc.ku.edu/~jsv/Papers/catalog/5SAMPLING_HISTOGRAMS.html;
Efraimidis & Spirakis, *Weighted random sampling with a reservoir*
(2006), https://doi.org/10.1016/j.ipl.2005.11.003; Carlyle & Paz,
*Realizations by stochastic finite automata* (1971),
https://doi.org/10.1016/S0022-0000(71)80005-3.
The new result is the distinction by observable **denominator key
differences** and a whole exact positive realization with real
mathematical bit bounds for arbitrary fixed nonnegative rational P,
not novelty of reservoir sampling or Cauchy rank itself.

## 1. General one-shot stochastic-state cut lower bound

For fixed total length T, split chronological histories into prefix
u of length s and suffix v of length T-s. Fix a query and target
readout class. Define the real matrix of one-shot probabilities

    H[u,v] = Pr(output class | externally fixed writes u v).

After u, let A[u,j] be the distribution of the stored state j.
For each state j and suffix v, let B[j,v] be the conditional
probability of the final output class when running all remaining
writes and query from that state. These are well-defined by
causality and independent fresh entropy; the clock is identical at
the cut. Then H=A B. In particular

    rank_R(H) ≤ #possible stored states at the cut.

This rank obstruction applies to arbitrary randomized update
algorithms, including algorithms with unlimited available
computation but bounded actual storage, not only linear
state-transition models. Having an arbitrary real probability
distribution over a small discrete state set does not evade this
factorization. Uncharged raw replay, external correlated entropy,
or observable history-dependent timing would invalidate the premise
that j is the full information state.

### Bad rational sequences supply exponentially many subset sums

Let x_d be a nonzero scalar rational sequence with minimal monic
recurrence p(X) of order r. The companion state
z_d=(x_d,...,x_{d+r-1}) is cyclic: if its rational orbit failed to
span Q^r, a nonzero rational linear relation among these coordinates
would give a smaller recurrence, contrary to minimality. Cyclicity
persists over any splitting field. Thus for any eigenvalue λ and
associated nonzero left eigenfunctional ℓ, ℓ(z_0)≠0. Otherwise
ℓ(z_d)=λ^d ℓ(z_0)=0 for all d.

If p has a noninteger rational coefficient, some prime absolute
value of a coefficient exceeds 1. By Vieta and the ultrametric
inequality some root has |λ|_p>1. If p is monic integral and all
complex roots have absolute value≤1, each nonzero root is an
algebraic integer all of whose conjugates have modulus≤1. Such
a root is a root of unity: its conjugates' powers are algebraic
integers with uniformly bounded conjugate moduli; their monic
integer polynomial coefficients (degree bounded) range over a
finite set. Therefore the powers range over finitely many algebraic
numbers, and two powers coincide. Zero causes only a finite
nilpotent transient. This is the usual Kronecker argument.
Consequently any bad p has a root with archimedean or prime-adic
absolute value strictly greater than 1.

Over that absolute value, |ℓ(z_d)| grows exponentially in d;
bounding a fixed finite linear functional by a constant times the
largest coordinate shows

    max_{0≤j<T}|x_j|_v ≥ c ρ^(T-r),     ρ>1.

The recurrence gives |x_{d+1}|_v ≤ C max_{j≤d}|x_j|_v for d≥r-1,
with fixed C from coefficient norms (sum in archimedean case,
max in ultrametric case). Thus the running record grows at most
by a bounded multiplicative factor on a new record. In the
archimedean case pick greedily the first record with magnitude
at least three times the last selected magnitude. A crossing
can exceed its threshold by at most the fixed C after a finite
initial prefix. Exponential final record then supplies Ω(T)
selected ages. Their absolute magnitudes are superincreasing:
the largest exceeds the sum of all previous magnitudes, even if
the x_i themselves have either sign. All binary subset sums
over these ages are distinct.

In the p-adic case take strictly increasing record norms.
The norms of nonzero rational x_j lie in p^Z, and a new
record jumps by at most a fixed number of valuation steps.
Exponential final norm again supplies Ω(T) records. A nonzero
difference of two binary subset sums has one uniquely largest
p-adic norm term, so it cannot cancel. Again all subset sums
are distinct. This proof needs no positivity of the difference
sequence.

### Cauchy cut for the denominator

Suppose a δ_{q,k} is bad. Keep every raw historical value equal
to a label v0 different from a prior-positive label v1. Then the
numerator for v1 is the fixed positive a=a_q(v1).
Vary the keys only between k0 and k on the selected Ω(T)
ages of δ, keeping all other keys fixed.
Split chronology at the median selected age, so both chronological
prefix and suffix contain Ω(T) selected ages. No regularity of
growth on a particular prechosen half is needed.

Distinct binary subset key choices on the older side give
distinct sums s_u; those on the younger side give distinct
t_v. The normalized probability matrix of v1 is exactly

    H[u,v] = a/(c+s_u+t_v),

where c contains the fixed prior denominator and all reference
weights. The denominators are positive for every such actual
history, although individual signed differences can be negative.
Taking equal-size subsets of distinct rows and columns yields a
nonsingular Cauchy matrix of size 2^Ω(T). One short proof:
a linear combination sum_i b_i/(z+s_i+c) has numerator a
polynomial of degree at most n-1 after multiplying the n distinct
linear denominator factors. If it vanishes at n distinct z=t_j
not at poles, the numerator is identically zero. Taking each
pole shows every b_i=0.

Thus rank(H)≥2^Ω(T), so the stored physical bits are Ω(T).
A direct exact rational recurrence needs at most O(T) bits in
fixed dimension for any history: a common rational denominator
D, positive integer lift of the augmented recurrence, and fixed
maximum row sum bound imply numerators/denominators ≤constant^T.
So the bad-difference worst-case order is actually linear, even
for randomized one-shot marginal realization (work not bounded
by the lower).

A fixed positive prior class is convenient and provided here. In
a no-prior variant a single fixed marker write of that class with
positive weight at a fixed age can play the same role if the
rest of the independent varying histories are available; deleting
one selected age does not affect Ω(T). We do not claim this for
a source that forbids those histories.

## 2. Constructive good-difference decomposition

If every δ_{q,k} is good, each is eventually a rational
quasi-polynomial: p divides X^e(X^L-1)^m, and on each residue
class mod L after the finite transient e the sequence is a
polynomial of degree <m in the quotient index. This follows
directly from the finite difference equation on that residue.
The parameters can be taken jointly for the finitely many keys
for one query. Pairwise key differences are therefore also
good. A common denominator of the finitely many rational
initial values remains a denominator for all later sequence
values because the recurrence is monic integral.

The source compiler finds every minimal scalar recurrence from
an n-dimensional realization by checking n equations using at
most the first 2n sequence values. Any proposed error recurrence
zero for n consecutive initial lags is zero forever by
Cayley-Hamilton on P. It tests cyclotomic support exactly:
if a root of unity has order d, its cyclotomic polynomial has
degree φ(d)≤r. The elementary inequality φ(d)^2≥d/2 follows
from the multiplicative prime-power formula (only a single 2^1
factor can be below 1), hence d≤2r². Exact polynomial gcds with
X^d−1 and division strip all repeated cyclotomic factors, after
stripping X^e. A remaining irreducible factor or nonintegral
monic coefficient is a bad certificate. This is not a finite
lag statistical test.

For query q define the nonnegative common baseline and correction

    μ_q(d) = min_k w(q,k,d),
    ε_{q,k}(d) = w(q,k,d) - μ_q(d) ≥ 0.

No subtraction of exponentially large numerical weights needed
to find the minimum: compare the δ polynomials relative to k0.
On each residue, every pair of these polynomials differs by a
rational polynomial. Its sign stabilizes beyond its (computable)
Cauchy root bound 1+max|lower coeff/leading coeff|. Constant
differences and identically equal polynomials have fixed order.
Consequently the minimizing key (deterministic tie ordering) is
eventually periodic. The source chooses a conservative finite
A and period L from these exact root bounds; may refuse before
materializing a large mask. No assertion that this certificate
is the least possible transient.

1. μ_q is a finite **positive rational realization**, although
   finding an arbitrary positive realization of a signed series
   would be harder. Use the deterministic one-hot age automaton
   with A transient states and L cyclic states. For each key k
   form a copy of P tensor its age shift, injection u_k⊗e0,
   readout r_q tensor the mask of age states choosing k. Direct
   sum over used keys. At any age exactly one key mask is 1;
   its total read is μ_q(d). Trim positive unreachable/read-dead
   states. Actual CP size, not only rank, can grow a lot.
2. ε_{q,k} is an eventual quasi-polynomial with the same
   period/degree, plus finite transient; it obeys a common
   monic integral recurrence dividing X^A(X^L−1)^m.
   Its first values are differences of δ values, never large
   common exponential terms. Maintain exact deterministic
   correction moment per query/value group with state
       X_{q,v,j}(T)=sum_{i≤T} ε_{q,k_i}(T-i+j)1[v_i=v]
   for j=0..degree(p)-1. Advancing one tick shifts the state,
   applies the signed monic recurrence for the last coordinate,
   and injects the finite correction column for the new key and
   label. The lane values are nonnegative mathematically;
   signed additions may be used in computing them. Every retained
   lane and fixed number of intermediate products has polynomial
   magnitude (sum of T polynomial-growth values) and fixed
   denominator. Thus O(log(T+2)) physical coefficient bits.
   Identically zero correction removes all its lanes.
3. All key-dependent history effects are now in the cheap exact
   correction. The remaining possibly large baseline kernel
   depends only on *age and query*, not historical key, and has
   a concrete positive realization (B_q,u_q,s_q). Its writes
   always inject the same u_q at every real tick. Therefore its
   positive state totals A_t=B_q A_(t−1)+u_q are deterministic
   functions of t/model, no information about historical values
   or keys. We may sample its value components without storing
   the large total or exact full class moments.

## 3. Positive reservoir with exact deterministic-total-free coins

For clarity consider one positive common realization B,u,s, with
column state and nonnegative rational coefficients.
At time t keep one sample R_i for each live state coordinate i;
its marginal over labels when the observed writes are externally
fixed is the normalized value mass at that coordinate. Let R_i
be absent at exactly zero state total. We do not assume different
coordinates' samples are independent.

Given A_t=B A_(t−1)+u, the correct replacement at coordinate i
draws an old coordinate j with weight B_ij A_(t−1),j or chooses
the new observed value with weight u_i. Copy the previously
sampled value R_j or the new value, simultaneously for all i
(read old samples only). The one-coordinate marginal is exactly
the positive linear recurrence normalized by A_t,i by induction.
Correlations between coordinates do not affect this marginal.
To read the baseline with s, draw coordinate i with weight
s_i A_t,i independently of its private value; return R_i.
The result has the correct one-shot marginal baseline weights.

Naively computing these categorical weights can need Ω(t)
number bits even though they are history-independent. The
following exact bridge avoids those bits even in mathematical
scratch, with paid polynomial expected work.

Augment the matrix with newest-write terminal coordinate *,
as row operator for backward paths:

    M = [[B,u],
         [0,1]],        A_t = first coordinates of M^t e_*.

The positive path ensemble from i to * in exactly t steps has
weights product of M entries. Conditional on success, its first
transition is j with weights M_ij (M^(t−1))_{j,*}. If j=* it is
the newly written value; otherwise it selects old R_j exactly.
A zero endpoint mass is discernible without precision issues
because all arithmetic is positive and exact zero is preserved.
A simple kill-chain envelope M/L for large row-sum bound L would
work with O(log t) space but can cost exponentially many trials.
This is not the selected general implementation.

### Balanced upward positive powers

Represent a nonnegative rounded number by a pair (m,e), denoting
integer m times 2^e. Zero is exact. Use a p-dependent upward
rounder with relative error 1+η, η=2^(1-p), and at most p+2
mantissa bits. Nonnegative sums have no cancellation. Form
a fixed balanced rounded-power family recursively:

    U_1 = round_up(M),
    U_n = round_up(U_floor(n/2) U_ceil(n/2)),   n>1.

All matrix entry inequalities are componentwise:

    M^n ≤ U_n ≤ (1+η)^(2n−1) M^n.

Induction: positive multiplication preserves inequalities; the
number of rounded factors in the balanced expression is n
leaves and n-1 internal nodes. Choose
p=1+ceil(log2(4n)) for a whole length-n bridge, so
(2n−1)η<1/2 and (1+η)^(2n−1)≤1/[1−(2n−1)η]≤2.
No learned/tuned precision threshold. This fixes a constructive
constant acceptance bound, not an estimated error probability.

For a positive rounded endpoint U_n(i,j), n=a+b, choose middle
state k from subprobabilities

    U_a(i,k) U_b(k,j) / U_n(i,j)

and an explicit fail outcome of the remaining mass.
Then independently check both subpaths in the same fashion.
At a leaf length 1, succeed with exact probability
M(i,j)/U_1(i,j). For any entire path, its unconditioned successful
probability telescopes to product M entries divided by U_n(i,j).
Thus success probability is (M^n)_{ij}/U_n(i,j)≥1/2.
Repeat failed trials with fresh entropy, never selectively
discard accepted paths. The accepted path law (and its first
transition) is exact. This is exact rejection sampling of a
finite positive bridge with a deterministic rounded superkernel,
not execution of an approximate predictor.

### Strict mathematical bit/storage bound in the implementation

Two issues require care; a loose promise of finite precision is
not sufficient.

**Exponent-gap-safe sums and exact categorical choices.** For
a fixed number of nonnegative dyadic terms, store disjoint
nonzero integer blocks at signed binary offsets. Sort by low
offset, merge overlapping/adjacent blocks by additions, only
shift across a gap when it lies within the current block
width. A carry cannot alter completed lower separated blocks.
Total stored mantissa width is bounded by a constant times the
sum of input mantissa widths (number of terms fixed), independent
of arbitrary empty gaps. This handles tiny positive masses
without underflow or hidden integers full of zero limbs.

To round sum S/D (D a bounded-size integer denominator), find
highest bit h of the sparse numerator and choose
e=h-bitlen(D)-p+1. Compute floor(S/2^e) from the blocks (a
bounded-size integer by construction) and whether any lower
positive bit exists. Exact integer division with upward
rounding then gives m 2^e, ≥S/D, with relative error ≤2^(1-p)
and at most p+2 mantissa bits. Fractional remainders of the
disjoint blocks have total <1, so no omitted carry in floor.
For fixed rational M, coefficients of every positive true
M^n entry are between constants a_min^n and (d a_max)^n;
rounding adds at most factor 2 on the bridge. Thus exponents
have magnitude O(n+log n), using O(log n) bits, including
the signed offset, not O(n) zero-filled limbs.

For exact subprobabilities represented as
a_i/D_i * 2^e_i, take the common integer denominator D via
LCM. Number of lanes is model-fixed, and each denominator
has O(log n) bits, so D itself does too. CDF boundary
numerators are sparse nonnegative dyadic block sums, each
between 0 and D. Sample a uniform integer z in [0,D) by exact
fair-bit rejection, then a uniform fractional U in [0,1).
Compare z+U to each boundary lexicographically:
compare integer parts, and if equal, stream independent
fractional bits of U against the exact sparse threshold's
bits. Keep only comparison flags and current bit index,
not the entire random number. At the last possible fractional
boundary bit, equality of compared prefixes places the whole
remaining dyadic cell to the right of that boundary. This
implements the exact half-open CDF and final failure outcome.
The raw offsets require O(log n)-bit index; even adversarial
entropy cannot grow a retained U prefix. Uniform integer
rejection uses O(log n) bits; expected fractional comparison
depth is O(log m) for m boundaries from a union bound on
dyadic cells (and fixed m), though deterministic worst depth
can be O(n). Independent true entropy is explicit, not a
finite-state PRNG assumption.

For a general positive categorical row with no prescribed
normalizing denominator (e.g. choosing among baseline and
correction read weights), use a uniform candidate proposal
and exact Bernoulli acceptance with its weight divided by
the maximum weight. Largest weight comparison is by sign
of exponent plus mantissa cross-products; only align when
top bits coincide (bounded shift). Expected proposals at
most the fixed number of candidate lanes, and accepted law
proportional to actual weights.

**No length stack or giant power cache.** Compute balanced
U_n and U_(n+1) with iterative binary-prefix doubling using
only two adjacent rounded powers and a constant number of
matrix temporaries. For even 2k, U_(2k) from U_k squared and
U_(2k+1) from U_k U_(k+1); the odd case similarly. Each
pair uses O(log n) fixed matrix multiplications. During
depth-first bridge checking, store only constant-bit endpoint
IDs and side flags per level in a packed bit stack. Recover
the current segment length by following the stored side bits
from the known root n, never retain O(log n)-bit lengths at
O(log n) levels. The stack has O(log n) bits. At each node
recompute needed rounded half powers, no giant exact shadow
and no growing array of times. Thus at fixed matrix size the
state plus mathematical working storage is O(log(n+2)).
Diagnostic unbounded counters are disabled by default;
measured instrumentation is explicitly separate. Python object
metadata/interpreter/allocator RSS are not a proven physical
peak; the representation describes a packed implementation.

For each bridge trial, at most n−1 internal nodes, each
requiring ≤2 bitlen(n) rounded matrix multiplications
(pair plus product), and n fixed leaf checks. The path-stack
length recomputation is another O(log n) fixed-small loop
per visited node. Acceptance≥1/2, so expected at most two
trials and ≤4(n−1)bitlen(n) rounded matrix multiplications
per conditioned source choice, plus the initial positive
endpoint check. For fixed dimension all intermediate
arithmetic is on O(log n) bits and all expected entropy
work polynomial. Per write the algorithm performs such
choices for all live coordinates of every *unused* replica.
Naive total through T writes is O(T² log T) matrix-operation
count at fixed model/read budget, with polylog integer
arithmetic overhead; query can cost another similar bridge.
No wall speedup is implied. Checkpointing more time layers
or additional work buffers is another paid resource choice.
This exact upper is stronger than exponential path rejection
but often much slower than the exact large-integer recurrence.

### Combine baseline, correction and prior

The exact correction for each value (plus its fixed prior)
is available as a small O(log t)-bit rational c_v. For baseline
coordinate i use upper weight b_i=s_i U_t(i,*), for correction/
prior lane v use b_v=c_v exactly. Propose a lane proportionally
to these upper weights using the exact max-weight categorical
routine. If correction/prior is chosen, return v. If a baseline
coordinate is chosen, independently accept via rounded bridge
checking with probability A_t,i/U_t(i,*); on success return
its stored value, on failure repeat the entire proposal.
All relevant upper weights dominate the actual weights within
factor 2, so acceptance≥1/2. The chosen coordinate's distribution
is independent of its private value for externally fixed writes.
Thus the exact one-shot label law is
(sum common μ masses + exact corrections + prior) / total.
No need to estimate a random denominator and divide by it.

A scalar trimmed common realization is recognized automatically.
For λ=B_00 and positive write u, replacement probability is
1/(sum_{d<t} λ^d). For λ<1, sample a geometrically decaying
age with parameter α=λ, truncated exactly at t (reject
out-of-range); newest iff age=0. For λ>1 use α=1/λ and
reverse age, newest iff sampled reversed index=t−1.
Conditional geometric generation uses O(log t) index bits and
expected 1/(1−α) Bernoulli trials per accepted sample, for
fixed α, despite the possibly exponentially small newest
probability. λ=1 uses uniform integer t; λ=0 always newest.
Read scalar total similarly: λ<1 baseline envelope u/(1−α)
with exact acceptance 1−α^t. If λ>1 rescale all weights by
λ^(t−1), use the same baseline envelope and accept
correction/prior c_v with probability α^(t−1); each finite
product implemented by sequential exact Bernoulli trials,
early failure. Include scalar read coefficient in u. For fixed
prior and no growing corrections this is bounded expected
work at fixed λ≠1; polynomial corrections may increase
proposal rejection by a polynomial factor, not claimed
constant-cost. Special routes selected by actual trimmed
realization, not input values/example tags. λ=0/1 exact
small weights are straightforward.

## 4. One-shot marginal is not repeated conditional sampling

The reservoirs' theorem is for a sample marginal over hidden
randomized memory with **externally fixed writes**. Reading a value
reveals information about the sampled memory. Reusing the same
sample, even with newly random readout coordinate choices, need
not have correct conditional distribution given the earlier
output. In particular teacher-forced single-query parity does not
establish a free autoregressive generator with the same law.

General strong obstruction: suppose for the same fixed T/no
new writes there are N distinct scalar Bernoulli probabilities
p_h among histories, and demand repeated query results with
conditional law exactly p_h after every earlier read. This is
the iid repeated output law for each h. Let Q_s be the complete
future output law conditional on initial finite random state s.
If a state s had positive probability after two histories with
different p, Q_s would be absolutely continuous with respect to
both iid infinite product measures. The latter are mutually
singular, by the almost-sure limiting empirical frequency.
Impossible. Thus sets of possible states must be disjoint
among all N distinct response laws; ≥N states required,
restoring the deterministic distinguishability lower.

For only L repeated conditionally correct reads, use the
distribution of the count of one result. The matrix indexed
by N distinct p_h and count j=0..L has rank min(N,L+1):
columns are the Bernstein polynomial basis of degree≤L, so
the evaluation map at distinct p values has the Vandermonde
rank. Any randomized stored-state mixture factors this matrix
through its state set. Thus B≥log2 min(N,L+1)−O(1).
No linear-in-T bound for polynomial L follows merely from
this finite-read rank lower; infinite or exponentially many
reads can recover the original strong obstruction.

For a key-independent bad absolute kernel with positive fixed
prior, take all keys fixed and vary binary values on the
superincreasing/valuation-record ages of §1. The denominator
is fixed, numerator values distinct, so N=2^Ω(T). This
recovers Ω(T) deterministic full-vector bits and Ω(T) bits
for arbitrary unbounded repeated conditional reads. Yet all
key differences are zero; the one-shot upper applies.
This is a genuine gap between legal output contracts.

Constructive finite conditional/autoregressive read budget:
maintain L_read independent replicas of the baseline reservoirs
from the beginning, with shared deterministic corrections. A
public policy chooses an unused replica for a read, executes the
exact law, and irrevocably consumes that entire replica (all
its potentially correlated coordinate/query samples). Unused
replicas remain independent with their original conditional
distributions given the public history: induct on writes and
reads. Writes determined by public past and query outcomes
update every remaining replica with fresh independent entropy.
A read uses only the selected replica and fresh independent
entropy. Conditioning on its output does not reveal any
unused replica's private state. Thus future externally or
adaptively chosen writes/read queries still have the right
conditional law for each unused copy, and the joint law of
the L_read reported draws is exact. Equivalently this
supports L_read exact free autoregressive draws with actual
updates fed back, not just externally fixed trajectories.

At fixed code/alphabet the replicas store O(L_read) label bits
plus O(log T) shared correction/time/working arithmetic. For
an unbounded pointer/value alphabet the price of storing a
sample is additional; no free arbitrary item identity.
This is not a claim that L_read copies are necessary for
every autoregressive model: special conjugate/recurrent
state laws can behave differently. Without retained raw replay
or an exact independent sufficient state, arbitrarily many
fresh replicas cannot be reconstructed after their past
random evolution has been forgotten. When the explicit
read budget is exhausted the source refuses exact conditional
reuse rather than silently presenting a correlated sample as
a fresh conditional draw.

## 5. Resource admission and actual negative comparator

The code exposes a generic direct exact rational recurrence
reader, supporting full probability vectors and arbitrary
fresh exact samples from them. It needs no raw replay once
initialized but has the actual potentially growing numeric
state. A cheap preflight bounds numerator/denominator widths
from a common integer scale D and maximum augmented integer
row sum. No model-specific threshold. The named reservoir
state bound uses actual correction polynomial coefficient
bound, common rational denominator, degree and declared
horizon/read count; its eventual logarithmic dependence
has potentially huge fixed compilation/matrix constants.
If a caller's declared retained-state-bit cap admits direct,
use it by default (no forced slower randomized route). If
the direct bound exceeds that cap and the caller explicitly
admits a finite sample-read contract, try the exact
good-difference compiler, constrained by named age mask,
baseline states and recurrence sizes. Bad difference gives
asymptotic linear lower, not automatically impossibility for
one particular finite cap. A conservative bound failure is
resource refusal, not proof no conceivable implementation
could fit. Scratch profile, compiled CP, source preparation,
read work and actual times remain separate; no hard whole
process memory/time admission is claimed by retained-state
selector. In particular no attempt to allocate a large
baseline just because asymptotic memory might be lower.

Exact sampling loops terminate a.s. and have bounded expected
counts as stated, not a deterministic worst-time cap. No
selective timeout/redraw conditioned on unobserved random
choices. If a hard wall contract is needed, a resumable
same-entropy implementation or a different declared law is
required. This source uses synchronous exact sampling. Fallback
must be selected before losing direct sufficient information, or
paid raw replay; it is not a claim that forgotten state can be
magically reconstructed. Source uses actual compiled matrices
and state-wire encodings for named byte costs; no separate
adversarial checkpoint loader here. The theorem describes
mathematical packed storage and real counted coefficients,
not Python RSS or GPU throughput.

Source-only actual control:
- One constructed positive kernel has a common exponential mode
  λ=2 and two parity-routed unipotent blocks, with
  w0(d)=2^d+(d if even else 2), w1(d)=2^d+(2 if even else d).
  Thus the bad absolute common mode coexists with good
  key differences, and the minimizing key changes at a finite
  crossing and then by residue. A second query sees the actual
  common scalar mode. The general compiler discovers period2,
  degree1, certified root bound2, finite transient6, 80 untrimmed
  and 38 live baseline lanes for first query, 10 correction
  lanes (shared each value). Second query has 1 baseline
  lane and 0 correction, scalar fast route. These results are
  not tuned to a natural dataset.
- 32 core checks, including a 12-cell exact sparse rational CDF
  grid partition, correction decomposition, actual scalar route,
  exhausted-replica refusal and one necessary bad-difference
  negative classifier. The bad K has recurrence X−2; a constructed
  split3+3 Cauchy witness has exact rank8. 205 actual positive
  bridge endpoint enclosure checks, 20 exact class-weight parity
  checks vs independent positive baseline recurrence and full
  direct state. Two independent replicas consumed, including a
  subsequent write using a past read outcome. The fixed
  SHA-expanded entropy transcript based on control CP is only a
  deterministic exercise of the algorithm; exact distribution
  is justified by proof and exact arithmetic controls, not
  sampling frequency or arbitrary seed selection.
- Actual source row CP 106 B; derived compiled RSC1 bytes3140
  B (positive minimum realization overhead is substantial).
  Compiled correction and baseline code counted, source compiler
  0.00681 s. Actual five-tick two-replica named state-wire peak124
  B, direct final named state wire25 B. Actual 3268 entropy bits,
  605 row draws; general bridge 592 matrix multiplications,
  900432 output-entry sums (includes zeros), 105 trial attempts
  in this transcript, 341 leaf checks /236 midpoints, packed
  depth3, max mantissa7 bits, max signed-exponent magnitude
  bit count3. Largest named returned pair matrix wire6084 B.
  Scalar second query used no general matrix bridge operations.
  Actual all-control CPU ~4.685 s (not a benchmark of natural
  throughput). No arbitrary repetition or GPU claim.
- Declared horizon5, read budget2, conservative mathematical
  retained state bound is direct323 bits vs reservoir601 bits.
  **Default selects direct**. This is the correct negative at
  this scale: asymptotic existence is not a practical win.
  Previous source report included a coarse exploratory scratch
  scalar proxy; final source exposes named pair matrix slots,
  per-entry precision/exponent, CDF boundary/blocks and stack
  separately rather than treating a coarse aggregate as a hard
  scratch cap. No sampler/control replay for that telemetry-only
  change. Exact arithmetic and selector's retained-state decision
  unchanged.

Artifacts:
- random_relative_dyadic.py: upward sparse dyadic arithmetic,
  exact scaled rational CDF, paired rounded powers, packed
  bridge sampling with bounded-bit arithmetic.
- random_relative_compile.py: minimal rational denominator
  difference recurrence, exact cyclotomic classifier, finite
  minimizing-key age automaton, positive trim, correction.
- random_relative_sampler.py: direct and randomized exact
  readers, independent consumable replicas, scalar geometric
  path, actual named wire encodings and resource forecasts.
- random_relative_control.py: one source-only mathematical
  control; no natural body, seed sweep or test/tune.
- Exact aggregate JSON records source-only verified counts.

This complements the earlier exact deterministic memory
trichotomy with a randomized contract that either still has
an information-state exponential-rank obstruction or admits a
constructive low-bit positive sampler. The large cost gap in
the actual control is essential: mathematically small retained
memory need not be fast or a useful learned language architecture
at comparable reasoning quality.
