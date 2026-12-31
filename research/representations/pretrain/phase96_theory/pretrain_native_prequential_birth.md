# Proper prequential architecture acquisition with a physical code reserve

## Scope and research decision

A model learner that can exactly maximize a raw latent likelihood times
a physical code penalty on a finite bank does **not** thereby have a
proper online predictive distribution. In particular, allowing a newly
discovered architecture to inherit hindsight evidence accumulated before
it was an available hypothesis gives probabilities that cannot generally
be reconciled with earlier prequential predictions. Conversely, an
unweighted fresh model switch forgets the cost of explaining which
architecture/operation/memory was acquired.

The useful primitive is a *causal code reserve*: a latent code can be
present under the prior, use a proper base until its first public
admission, and then execute its learned continuation. An entire disjoint
slab of candidate codewords can be activated at once without enumerating
the codes or replaying any old active model. It is necessary to count
physical code mass, not to reuse a hard MDL winner. This result is about
predictive probability and correct learning credit for architecture
birth. It does not assert good language modeling, efficient arbitrary
program inference, a bounded-size active posterior, or GPU speed.

Primary literature consulted:
- Herbster and Warmuth, *Tracking the Best Expert*, Machine Learning 32
  (1998), pp. 151–178, https://mwarmuth.bitbucket.io/pubs/J39.pdf.
  Fixed-share code tracking establishes the classical switching
  log-loss idea.
- Van Erven, Grünwald, de Rooij, *Catching Up Faster by Switching Sooner*,
  https://arxiv.org/abs/0807.1005; switch distributions remedy a
  traditional Bayesian catch-up problem.
- Koolen and de Rooij, *Combining Expert Advice Efficiently*,
  https://arxiv.org/abs/0802.2015, especially §§2–5 (expert sequence
  priors as HMMs, forward prediction, switch codes).
- Koolen and van Erven, *Switching between Hidden Markov Models using
  Fixed Share*, https://arxiv.org/abs/1008.4532, especially §§1.2, 3–5.
  The distinction between whole-history learning and local learners
  is essential when an architecture has private memory or activation
  state. Restart, freeze/sleep and warm replay are distinct semantics.

No claim that Bayesian switching, Kraft priors or variable elimination
are new. The present integration addresses previously missing
requirements of exact tied low-bit row/operation code priors with
nonadditive dictionaries, latent raw-prefix care, fresh domain support,
physical code accounting, and proper causal architecture-state
acquisition. It is a source-only task. No natural data, heldout,
fitting, existing natural checkpoint, or paid compute used.

## 1. Actual code and prior

Let c denote a valid, semantically complete physical description, not
an option index. Assume one fixed public decoder: the same byte code
always determines the same operation/representation semantics. Shared
provider/compiler code and all data-dependent input/side information
must be accounted separately if they are not fixed public resources.

For the actual GDC1 code, the fixed magic, length-delimited program
prefix, group count, mode tag, length-delimited rows, and known map
length form a self-delimiting prefix-free set of byte strings. A valid
direct code consumes exactly n rows; a packed dictionary code consumes
exactly k dictionary rows and ceil(n ceil(log2 k)/8) map bytes; a ULEB
dictionary code consumes exactly n self-delimiting rank integers.
Consequently the decoder determines the end without an external file
length. No valid complete code is a strict prefix of another. A subset
such as canonical minimum-byte representations is also prefix-free.

The literal fair-bit ticket for code c is

    w(c) = 2^(-8 |c|_bytes).

Kraft gives sum_c w(c) ≤ 1. The rest can represent invalid or incomplete
codes and can be assigned a fixed proper base. There are two distinct
laws:
* Canonical: one chosen minimum-length (then lexicographic) code for
  each physical underlying row assignment, ticket w_min.
* Descriptions: every valid tagged mode counts as a different prior
  ticket, even if several decode one row assignment, and their masses
  add when semantically and dynamically interchangeable.

The canonical sum cannot be obtained by summing independently optimal
mode priors: max inside the sum is not sum. In GDC1 each assignment has
exactly three tagged modes, so

    w_min(c) ≤ sum_mode w_mode(c) ≤ 3 w_min(c).

For the same finite normalized model bank this bounds the corresponding
model prior ratio both ways by 3. It does NOT equate the two mixture
laws. A canonical MAP solver may omit a pointwise dominated code mode
or dominated assignment. A probability sum may not omit a valid mode
(or a positive nonwinning assignment). Only identical coefficient
signatures can be aggregated by adding their masses.

Choice of prior namespace matters. For the universal literal code
space use Z0 = 1, including invalid residual codes in the dormant base.
For a predeclared finite **disjoint** union N of actual code rectangles
one may use the conditional code law instead,

    Z0 = sum_{c in N} w(c) > 0,     prior(c) = w(c)/Z0.

This removes the extremely small common header mass and is often a
better modeling prior when the program/menu is already common
knowledge. It must be fixed and normalized before original predictions.
A subsequently discovered larger menu CANNOT change Z0 of past
predictions. An additional namespace can be allocated a separately
accounted public causal birth ticket instead (see §4). Conditional
normalization changes a statistical prior, not the physical memory cost
of the menu, code, active state or compiler. Those remain charged.

## 2. Exact local code mass, no full global likelihood ADD

For a rectangular slab with finite tied groups θ=(θ_1,...,θ_n), let
B encode the actual complete row bytes for every offered option. Let
f_i(θ) be the exact local conditional observation factors (or complete
frame likelihoods) produced by proper latent inference. Bound
0≤f_i≤1. The product must represent the full intended raw likelihood:
all latent sums, shared aliases, censor/STOP and normalizers already
accounted. A sum/product over incorrect independent latent factor
approximations is not admitted. Off-care factor values are permitted
only when the retained previous zero product provably annihilates
them, as in the prior LPS1 compiler.

On the actual admitted domains D define

    C_E = sum_{θ in D} w(code(B,θ)) product_{i in E} f_i(θ),
    C_E(x_S) = same sum with θ_S=x_S.

The exponent 8 multiplies actual bytes, including program prefix and
self-delim framing. This is a finite rational partition function, not
minimum fee. It can be computed by variable elimination over local
factors without materializing all θ. Every sparse local row stores
its nonnegative rational coefficient. Each elimination table has
(a) current separator assignment, (b) eliminated groups E0, and
(c) the exact code-price signature of these eliminated groups.
Eliminating a group appends its selected row once and sums equal
(separator, signature) labels. Joining factors with disjoint E0
multiplies positive coefficients; reconvergent assignments add.
There is no MAP dominance deletion.

Signatures:
- Direct mode: sum of selected physical field occurrences' entry
  lengths, counting each selected group once. When candidate row sets
  of different groups are disjoint, every dictionary has k=n entries
  with the same sum of entry lengths plus a strictly positive
  dictionary/map overhead. Direct is then canonical on the whole box,
  so one additive signature suffices.
- Packed dictionary mode: while eliminating groups an actually used
  row r is *open* if it can still occur in a group outside E0. Keep its
  row identity. When every possible user of r lies in E0, close it:
  store only one distinct-row count and its physical field-byte total.
  For disjoint E0 blocks, closed rows cannot occur in the other block
  or any later choice. Join by open-set union, closed counter addition,
  then close newly complete rows. At end the exact packed byte count
  depends only on k, total entry bytes and n.
- Canonical with k_max≤256: fixed packed indices need at most 8 bits
  per group, so ULEB map never has shorter length (at least one byte
  per group). Retain **both** direct additive length and packed
  signature for each partial assignment. Final ticket uses the
  smaller of their exact lengths. Ties have identical ticket.
- If k_max>256, the ULEB mode can matter; keep full selected row ID
  histogram. Sorted dictionary rank of each row then determines the
  exact ULEB length; direct and packed lengths are also functions of
  this histogram. Choose canonical minimum only after all groups.
- Descriptions prior: run actual direct, packed and ULEB ticket
  contractions, including dominated lengths because their codewords
  have real positive mass. Sum physical modes once, separately, not
  a second latent data event.

Correctness follows by induction: a table entry sums the product of
the included likelihood factors over all eliminated assignments with
exactly that code signature and current separator assignment. Join
matched separator values; disjoint eliminated groups are independent
summation coordinates, not assumed independent random evidence.
Projection sums distinct eliminated options, each selected physical
field is charged once. Identical signatures have identical final
physical code lengths for every remaining choice; in particular a
closed row cannot merge with a future row. Hence final weight and
sum can be computed from the signature alone. A finite disjoint
physical-code partition adds exactly; physical aliases across slabs
would double count and must be rejected.

For causal prediction, at a known prefix h the current event factors
E fix the existing posterior. Let g_y(θ) be the proper next-symbol
conditional law including STOP, evaluated on the positive prior
care. Then

    M_y = sum_θ w_θ F_E(θ) g_y(θ),
    sum_y M_y = C_E,       P(y|h,active) = M_y/C_E.

For a query depending on scope S_y this is just

    M_y = sum_{x_S} C_E(x_S) g_y(x_S).

Retain a common union of query scopes, or one actual marginal per
distinct scope; an exact structural signature/cell proxy selects the
smaller planned route. It is not a wall-time guarantee. Actual joins,
projections, row count, coefficient widths and named serialized
payload are charged. This uses the same care-safe latent score
compiler on each query fork. No full global code/likelihood ADD
needed. The selected outcome commits the matching prepared latent
successor once and appends precisely its conditional factor. Strict
censor and STOP remain distinct outcomes.

Limit: exact inference is generally #P-hard even if every code has
the same length. Given a Boolean CNF, choose n groups each with two
equal-byte-length distinct row records, each group's possible rows
disjoint from all others. Direct GDC1 is canonical with equal ticket
for every assignment. A proper finite deterministic producer given
θ emits one of two raw bytes for each clause according to whether it
is satisfied, and then STOP. Observe the all-true sequence. Each
local likelihood factor is the 0/1 indicator of one clause's
satisfaction. Its total probability under the normalized uniform code
namespace is #SAT/2^n. The formula is a fixed public program input
and its cost is paid. Exact inference/online joint probability in
polynomial time for all such inputs would solve #SAT. This is not a
restriction of one factor representation. A scalable architecture
must exploit actual structure, certified bounds or explicit refusal;
no general compact posterior/time theorem follows from the short
individual codewords.

## 3. Dormant reserve theorem and exact warm start

Let h be the entire emitted raw prefix (not including STOP) and
B(y|h) a proper base continuation on every admissible history,
including histories reached only through a native branch. A policy
chooses finite disjoint physical code slabs for admission at public
stopping times, before observing the next symbol. All resource
admission/proposal logic, side information and any policy random
choices are public/predictably determined (or independently sampled
under a declared joint policy). It cannot inspect a future target.

Generative interpretation: sample a single latent description c from
the initial code prior (invalid/unallocated residue is a distinguished
base-only option). Until its code is first admitted by this public
policy, the branch emits B. At admission initialize its future
continuation law from the visible h. That continuation may be:
* a cold start with a declared seed;
* a warm start obtained by exact causal replay of c on h;
* an exact state transport from another representation if a separate
  certificate proves the same conditional continuation;
* a declared base fallback if the old-code raw-prefix event has zero
  mass or the intended alternative is undefined. If resources cannot
  establish the warm state, defer admission rather than invent it.

The continuation must be proper. Local prediction normalization alone
does not imply termination under arbitrary switches; here there is
at most one activation per latent description and an optional one-time
permanent base retirement. Suppose B is proper from every possible
start history and every selected native continuation is proper from
its specified state. With finitely many update transactions at each
raw prefix, the stopped law is proper: before a switch, an infinite
no-switch trajectory would be an infinite B trajectory (null).
For every possible finite activation history, each subsequent
native law is proper, and a finite retirement restarts a proper base.
Countable union over finite histories and codewords remains null.
Unbounded repeated adaptive switching among individually proper
models would require a separate common STOP/drift resource witness;
individual properness is insufficient (a switch can always reset the
next delayed stopping opportunity). No such unbounded switch theorem
is claimed by this implementation.

Let S=Z0 minus the unnormalized actual code mass already allocated
(invalid residue stays in S when Z0=1). For each unallocated code,
prior likelihood of observed h is B(h), independently of when it
might later be discovered. If Q(h) is our true mixture prefix mass,
the dormant posterior mass is exactly

    d(h) = (S/Z0) B(h)/Q(h).

This remains true even if the birth policy depends on the entire
previous raw prefix and current model evidence. It follows by
fixing the observed h: every code still dormant along h has made
exactly the same past B predictions. Coordinate identity of physical
codes must be stable. The same semantically identical codeword
cannot spend its prior mass twice. Permanently base-redirected mass
is NOT an unallocated code ticket and is kept separate from d.

At the next public admission let C be a disjoint code slab, ticket

    λ = sum_{c in C} w(c) ≤ S.

For warm conditional states, replay each code's model on h only
conceptually. In the local symbolic compiler determine the positive
warm-prefix support by replacing each complete prior factor
f_i(c) with the exact indicator 1[f_i(c)>0]. The product of local
indicators is exactly the warm care event. It discards all replay
numerical likelihood. Previous care-fill values elsewhere cannot
make a dead model live because the earlier exact zero factor is
retained. Fresh slab uses its own support-union compiler. No
extension from old off-care values is valid. Let

    λ+ = sum_{c in C with positive replay support} w(c).

This can be computed by the same positive weight contraction, no
explicit per-code replay likelihood product or code enumeration.
For the alive part, the initial conditional future model weights are
w(c)/λ+, not posterior proportional to w(c) P_c(h).
For the rest, the declared base fallback is used; there is no
conditional native prediction on an impossible native prefix.

Transaction before next emission:

    transferred live posterior = d λ+/S,
    transferred permanent base = d (λ-λ+)/S,
    remaining dormant d'       = d (S-λ)/S,
    remaining prior S'          = S-λ.

If λ+=0 or d=0, no active positive subscriber is needed. No
renormalization of other active hypotheses. All terms nonnegative
and sum unchanged. In particular **Q(h) is unchanged**. The
initial conditional state may encode raw information from the entire
history via exact replay, but assigning its old likelihood as
evidence is false: this branch has already emitted h under B. The
resource cost of that replay still exists. A semantic/structural
state inheritance certificate can avoid the replay only if it
recovers the same current continuation state; new off-care models
cannot use existing old factors without proof.

For retained active slab a, store its normalized external posterior
weight m_a and a conditional internal code mixture represented by
the code tickets times the warm indicators times only **post-admission
observation factors**. The inner denominator Z_a is the corresponding
code partition mass. Upon next byte/STOP y,

    q(y) = (d+b) B(y|h) + sum_a m_a (M_{a,y}/Z_a),
    d <- d B_y/q,    b <- b B_y/q,
    m_a <- m_a (M_{a,y}/Z_a)/q,    Z_a <- M_{a,y}.

The active state receives selected latent event filter; b is
permanent base-only posterior. Zero-probability branches can be
discarded exactly. Their *spent* code identities remain spent. The
posterior remains normalized, and true raw prefix probability
multiplies by q(y) once, including STOP when observed. This proves a
proper exact causal predictor and generator, distinct from assigning
pointwise MDL scores to prefixes.

Finite normalized namespace membership is checked in actual row
bytes, not option IDs. For two same-prefix/same-number-of-group
rectangles their physical assignment intersection cardinality is
the product of cardinalities of their per-group row-byte
intersections; otherwise 0. Since namespace rectangles are disjoint,
a new rectangular slab is entirely within the namespace exactly
when the sum of these intersection counts equals its own volume.
This is valid for canonical or all-description prior with fixed
mode set and physical decoder. It avoids enumerating old models.
Outside offers cannot expand/renormalize the frozen namespace.

## 4. Regret, conditional priors and the limits of hindsight

For any selected alive code c activated at h with preactivation
base probability B(h), the never-retired path contribution to
later raw suffix x (including STOP) is

    (w(c)/Z0) B(h) P_c^warm(x|h).

Thus Q(hx) is at least this contribution. In particular its excess
suffix log loss relative to the true chosen warm law obeys

    -log2 Q(x|h) + log2 P_c^warm(x|h)
         ≤ 8|c| + log2 Z0 + log2(Q(h)/B(h)).

Equivalently the fee is minus the actual posterior mass of that
individual code just after birth. This comparison includes the
actual historical base score, not the code's unavailable hindsight
prefix score. Use only positive probabilities and the actual
activation event of the public policy. In the fixed-bank-at-origin
special case, this is the familiar Bayesian code-prior logloss bound.

A useful generalization is to allocate a public birth-class share γ
of the conditional dormant reserve at a later stopping time to a
new finite menu, normalize its physical tickets by its own
Z_menu, and keep the unallocated reserve outside that menu. This is
proper because the transition splits a known mass into exactly
summing parts *before* the next raw event. A comparator's cost has
an explicit -log2 γ share fee, the earlier reserve survival shares,
the code fee plus log2 Z_menu, and any ancestor/selection-description
price. Arbitrary data-dependent *causal* proposals are allowed
inside a public scheduler; providing an arbitrary retrospective
choice of proposal or activation time for free is not. For an
unbounded set of switch times or menus one may put an explicit
prefix-free code on their public descriptors, or another proved
normalized transition law. Multiplying all transition shares and
actual emission probabilities yields the corresponding pathwise
mixture lower. More complex recurrent mutations require a proper
latent transition/resource witness; this generalization is a theorem,
not a separately implemented recurrent mutation engine.

Hard MDL chooses c maximizing w(c) P_c(h). Its prefix envelope
M(h)=max_c w(c)P_c(h) is generally not a semimeasure: two equally
weighted deterministic one-symbol laws emitting different symbols
give sum_y M(y)>M(empty). Ratios M(hy)/M(h) need not normalize.
Selecting the current MDL winner and using its next law can be a
proper causal decision rule (with proper stopping contract), but
its prequential likelihood is not the hindsight product of the
final winner. Over complete words one may normalize the envelope
by its total mass and derive proper inside sums, but calculating
those sums is a different, generally hard task.

More generally for any finite partition of completed histories x
and positive comparator score envelope W(x), every predictive
probability Q with Q(x)≥W(x)2^(-r) for all x must have
r≥log2 sum_x W(x). This is sharp by normalizing W in that partition.
With 2^n possible arbitrary n-bit histories, a historical model
constructed AFTER seeing x can claim hindsight deterministic score
1 for each distinct x. No proper online predictor can give
all of them code length less than n bits; any missing model/code
selection information must be paid somewhere. This is the elementary
normalized-maximum-likelihood lower argument, not a new Shtarkov
theorem. Support birth at public time can greatly improve future
prediction, but cannot be used to retroactively eliminate this
price. A minimum physical checkpoint chosen later is not itself a
prequential prior.

## 5. Resource-admitted exact and explicit approximate fallback

Code mass and all prediction contractions support named table cell,
live label, pair, retained rational width, named payload and output
row limits. If one route refuses, it returns no purported exact
marginal. Birth is transactional: failure leaves the exact old
posterior, allocation registry and prefix untouched. Continuing
with a refused birth still dormant defines the stated new public
admission policy, not a proof of equality to a counterfactual policy
that had successfully activated it. A next-law refusal cannot be
silently converted to an arbitrary distribution; either defer
or execute a separately declared proper fallback.

One such optional fallback is **retire/redirect** at a public
boundary. Take a set of active subscribers of exact current
posterior mass p, permanently transport their whole mass to B,
discard their state, and retain their spent-code identities. Do
not renormalize the remaining active hypotheses, do not credit
the redirection to the unused architecture budget. This is exact
execution of a changed proper model.

For the original no-redirection reference, fix the same public
birth schedule and retirement-decision policy (simulate the
implemented policy if its resource decisions depend on its own
posterior). Couple both processes, including their latent code,
until the first time the chosen path is redirected. Prior to that
time all states and decisions on the common path agree. Thereafter
the implemented path uses its proper base; the reference could
continue its old proper law. Their total stopped-output TV is at
most the probability of such a first redirect, equal in the paired
processes. If on every reachable history at boundary t the total
selected posterior redirection mass is at most a declared
ε_t, then

    TV(total stopped laws) ≤ min(1, sum_t ε_t).

An actual conditional mass receipt at one observed history is
not by itself a uniform bound over all histories. An expectation
under the implemented law of the summed first-redirect mass also
gives a coupling bound. Warm-impossible fallback belongs to the
model definition rather than approximation to an undefined
conditional law. This theorem does not bound future log loss
or rare-prefix posterior uniformly: deleting an arbitrarily rare
current branch concentrated on a long later string may leave the
fallback with exponentially small probability of that string. TV
can be tiny meanwhile its conditional log loss grows without bound.
No exact/full-quality guarantee is made for unapproved posterior
truncation. Per-code proper stopping proofs or uniform future drift
are distinct from runtime limits.

The exact reader supplies an entire next vector and selected
update; it can sample with a retained dyadic uniform interval.
All births/retirements are forbidden while an entropy draw is
in progress. If a finite entropy cap is reached, retain the
interval and resume the same U; no redraw selected by outcome.
The checkpoint is a canonical **replay** log, PXB1 for the literal
all-code reserve or PXB2 for a predeclared finite namespace,
including actual visible history, successful birth/retire
transactions, actual book/domain bytes, STOP, and pending entropy
bin. Restore reconstructs the exact prior and causal states by
replay using the same trusted provider/decoder, with corresponding
cost. It does not magically avoid full history retention or prove
validity against arbitrary external program implementations.
Large integer arithmetic, exact comparisons, private provider
scratch, Python object metadata, hash/index caches, retained
diagnostic receipts, and transient rational products are not
bounded by the named semantic payload caps. No allocator/RSS or
hard deadline claim. The generic single-state branching and
query implementations may retain substantial shared DAG arenas;
when a cost cap fails, an exact refusal or separately declared
changed law is the honest action.

## 6. Source and actual control

New source:
- prequential_code_mass.py: exact positive code-ticket marginals,
  canonical and all-tagged routes, local query-scope selection,
  warm-indicator factors, named resource controls.
- prequential_birth.py: actual disjoint code box registry, reserve
  transaction, warm latent subscriber, optional finite namespace,
  exact full next vector and selected update, explicit retirement,
  retained CDF entropy, PXB1/PXB2 replay reader.
- prequential_control.py: one existing constructed seven-capture
  provider with actual row records and 128 finite parameter
  choices, separate independent analytical reference, not a data
  study. The same prior source is reused only as a correctness
  witness for a genuinely new prequential semantics.
- prequential_namespace_control.py: six necessary short checks
  of the new finite normalized namespace ABI, reuses already
  independently checked code masses (no additional model sweep).

Dependencies previously audited: global_row_code.py, parameter_map_ve.py,
latent_capture_factor.py, latent_symbolic_decision.py,
latent_symbolic_factor.py, latent_projective_graph.py,
latent_projective_filter.py, lazy_projective_{score,care,support,control}.py,
and their imported exact helpers/row codecs. Provider program
semantics remain a declared public external contract.

Absolute-code-reserve control:
* 53 assertions, 220 complete exact next-law entries (=20 × 11),
  including STOP. Both physical code priors equal independent
  reference sums (all 128 actual assignments audited per control run),
  and description total strictly greater than canonical.
* Fixed two disjoint 64-model slabs, old active from origin; second
  admitted only after a public one-byte history. Half by assignment
  of the new slab has replay-zero support and is instead routed to
  permanent base; true weighted support and code mass are exact.
  The new live prior uses the actual previously paid base probability
  rather than the native replay probability. Prior-prefix probability
  unchanged at birth. A repeated physical slab is rejected, an
  inadmissible new live-cap offer leaves state unchanged.
* Exact entropy cap/resume from PXB1 319 B replay snapshot: 5
  entropy bits choose the already declared control outcome, not a
  randomness-quality benchmark. State and law match replay.
  Retire a whole live subscriber under its exact conditional mass
  budget before STOP; smaller zero budget refuses; reference
  transports exact same mass. Retire changes future law explicitly.
* Actual canonical prior mass approximately 1.13196e-72; old code
  slab mass 2.39702e-94. Total descriptions prior differs exactly,
  though only at about 3.6e-15 relative because canonical mode
  strongly dominates the longer encodings here. New live code
  mass cannot be casually rescaled to overcome the gate in this
  all-code prior. This is the reason to support separate *declared*
  normalized namespaces, not arbitrary free prior tuning.
* Actual control used local named contraction on the two active
  slabs, no production full assignment walk: 42 completed
  route evaluations (including 4 initialization code-mass routes
  and 38 full-law query contractions). 371 local cells, 309 ADD
  edges, 1251 matching label-pair multiplications, 504 same-label
  sums, 252 projected labels. Peak per-route 18 live labels,
  198 B named factor coefficient/signature payload, 400-bit retained
  coefficient width. These are actual counted route records, not
  a complete allocator or speed measure. Additional raw-state
  query cost: 220+198 selected-event filter forks (all outcomes
  offered, selected successor retained), and one warm replay in
  each fresh admitted observer. Replay construction calls are
  separate; per-report totals exclude abandoned pre-snapshot
  instances and the independent code-mass check.
* Peak named committed model-state payload 2370 B (includes replay
  log and local states; does not count entire backing arenas or
  temporary all-query overlap). Per-slab prepared serialized upper
  3939 B and 3829 B; live selected state named peaks 716/706 B,
  actual codebook/domain record 149 B each. Final PXB1 replay log
  432 B. Retired code assignments remain in the successful log.
  Actual whole source-only CPU control wall from Python timer
  0.748 s on the aggregate-capture run. A prior completed run
  exited0, 2.034 s, but the tool truncated its long aggregate;
  one identical repeat solely recovered the required proof/cost
  receipt (not another data or hyperparameter experiment).
  Tool/setup overhead and actual source-only execution separately.
  No meaningful natural throughput claim.
  A source-only telemetry hardening subsequently drops marginal maps
  from retained operation receipts (including on refusal); no arithmetic
  or admission changes, no extra replay.

Finite normalized namespace control:
* Same exact physical bank mass, now Z0 predeclared and conditioned
  before first emission. Old prior mass ~2.11758e-22, true initial
  s probability ~1/11. After disjoint new admission the remaining
  reserve and dormant mass are exactly zero; live warm mass nearly
  1 (exact rational in aggregate), historical-dead part still
  separate permanent base (~1.26218e-29). These numbers reflect
  actual code lengths, not fitted mixture rates.
* Outside-namespace new code rejects before any historical
  renormalization. PXB2 replay retains exact normalized namespace,
  exhausted reserve, same prefix and all 11 next-law entries.
  6 checks, actual 469 B replay log, peak named committed state
  979 B, 0.359 s source-only including the new replay. No data.

The aggregate records exact fractions, actual codework/row counts,
receipts, state sizes and measured control times. Actual low-bit
checkpoint choices by themselves need not imply cheap Bayesian
inference. A proper adaptive learning architecture must select and
price a predictive prior, acquisition timing, full compiler/replay
and retained state, or explicitly choose a different prospective
model. Hard paid structural search remains useful as an acquisition
proposal engine, not a license to give proposals past likelihood
they did not generate.
