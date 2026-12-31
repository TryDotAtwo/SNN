# Joint low-bit additive odds architecture selection: exact price dual

Scope: source-only, no raw corpus/heldout/quality rerun, no GPU. This is a
general finite architecture/search method, not a claim of global language
model identification. Earlier two independent raw RFA paid gains motivate
joint register growth; the source-only native effective row integration was
separately reviewed and run by root (full controls .800 s, previous actual
PG345 checkpoint bytes only, no old text). 

## Mechanism and general obstruction

Let observed proper base bit probability p_i in (0,1), counts c0_i,c1_i
from exact grouped causal histories, N_i=c0_i+c1_i. Any fixed causal
integer feature matrix a_ij and positive primitive ratio r_j defines
z_i = Σ a_ij log2 r_j; q_i = p_i 2^z_i/(1-p_i+p_i 2^z_i).
This covers independent/coupled finite register graphs and shared
factor/ticket exponents once their causal trajectories are specified.
All bits proper for every raw history; no target labels enter features.
Raw log2 gain is

    Φ(z) = Σ [c1_i z_i − N_i log2(1−p_i+p_i 2^z_i)].

Payment is exactly −8*(actual portable bytes−old bytes). Earlier local
one-factor head fitting remains a proposer, not a complete joint search.

For ANY fixed birth order k≥1, a finite ticket menu containing 1 and a
ratio r>1 can exhibit strict one-block MDL stagnation while a larger joint
birth pays. Construct k+1 shared factors. For each adjacent pair i,i+1,
a nuisance row has balanced outputs (one 0, one 1 each repetition) and
odds (r_i/r_{i+1})^m; another signal row has observed 1 and odds r_1.
Base p=1/2 everywhere. Every nonidentity assignment with at most k
active factors has an unequal adjacent ratio. For fixed finite menu, the
largest balanced pair LR 4x/(1+x)^2 with x=(a/b)^m, a!=b, tends to zero
as m→∞ uniformly over the finite distinct pairs. All other balanced
ratios ≤1; signal LR≤2. Choose the least m satisfying the exact
max-pair LR<1/2. Hence every nontrivial ≤k-factor assignment loses
even before code fee. But all k+1 ratios equal r cancel every nuisance
and improve the signal LR to 2r/(1+r)>1. A finite physical checkpoint
pays after enough repeated instances. These are valid causal features:
an autonomous finite position register (reset at document boundaries)
chooses the row before its bit. Use two reset documents of lengths k+1
and k: the first has k nuisance zeroes and one signal one, the second
has k nuisance ones and no signal. The predictor uses only the causal
clock, not supplied length or current target. No target label enters
feature construction. This disproves universal
completeness of bounded-order strict greedy births in this declared
architecture class; not a universal lower bound against other learners.

A more compact actual RFG1 k=1 control has two equally frequent causal
rows from previous raw bit, powers (2,2) then (2,3), targets 1 then 0.
Primitive menu {1/2,1,2}. All four nonneutral singleton raw choices
lose. Joint (2,1/2) makes first odds1, second odds1/2, LR 4/3 per pair.
The actual adaptive portable wire is 38 B; smallest exact repeat count
for (4/3)^N>2^304 is N=733. Exact net +0.222486971... bits, certified
interval [0.178894,0.223633]. Full finite code search compares the
9 allowed assignments, proves optimum value using 3 popped nodes,
one actual encoded leaf and 4 pruned nodes. Independent decoded
periodic prediction checks validate both grouped probabilities and reset
cycle. This is logical/physical-code counterexample, not learned
natural reasoning or a speed benchmark.

## Exact dual with arbitrary actual code cost

For every Bernoulli anchor π_i∈[0,1], relative entropy identity gives

    Φ(z) ≤ C(π) + Σ_j R_j(π) log2 r_j,
    C(π) = Σ_i N_i KL_2(Ber(π_i)||Ber(p_i)),
    R_j(π) = Σ_i a_ij(c1_i−N_iπ_i).

Proof: log2(1−p+p2^z) is the log-partition function; its Fenchel
conjugate is Bernoulli KL_2, or subtract the two sides and obtain
Σ N_i KL_2(Ber(π_i)||Ber(q_i))≥0. Equality at π=q. This is standard
log-partition/entropy conjugacy (Wainwright and Jordan, Graphical Models,
Exponential Families, and Variational Inference, 2008, §3.4,
https://www.cs.princeton.edu/courses/archive/fall11/cos597C/reading/WainwrightJordan2008.pdf).
The contribution here is its exact rational, actual-code architectural
support oracle, not novelty of Fenchel duality. Related safe-screening
literature handles specific regularizers; see 2022 primary paper
https://arxiv.org/abs/2202.00467; our arbitrary physical codec has
nonmonotone refunds/representation switches, not that l0-l2 penalty.

For any finite set of actual architecture logit vectors and physical
lengths (z_v,c_v), define

    U(π)=C(π)+max_v[(c1−Nπ)·z_v −8(c_v−c_old)].

This upper bounds ALL joint combinations, including synergy, not just
one coordinate. Moreover inf over π equals the optimum of the
continuous convex hull of (z_v,c_v). Proof: the hull is compact, smooth
concave objective Φ(z)−8(c−c_old) attains maximum; at (z*,c*) the
supporting gradient (c1−Nq*,−8) maximizes its affine functional on
the hull, and π=q* yields equality in the Fenchel expression and
support bound. Finite menu ensures continuity, and rational π anchors
are dense, so arbitrarily tight rational upper certificates of this
convex relaxation exist. Relaxed geometric logit interpolation and
averaged code length are NOT a deployed model; integrality gap may
remain. No global efficiency guarantee.

Any causal architecture candidate, even varying operator trajectories,
defines an observed logit vector. To implement the support oracle over
an offered set of such trajectories, factor columns can denote their
causal state/phase fields. Its reward is linear in each field. Existing
exact reverse all-use op forest can sum directed per-event dual residual
weights times the proposed log odds over each candidate trajectory; no
need to materialize all dense feature columns. Simultaneous edits only
add independently when their affected effect components are separate;
otherwise actual joint graph/prefix trajectory is the authority. This
connects operation selection to the same dual, not a proof of unseen
architecture enumeration.

## Branch and bound and finite code DAG

For fixed causal feature columns, each unassigned ratio belongs to a
finite positive menu. At anchor π, maximize every remaining R_j log r_j
by selecting the largest or smallest ratio according to sign of R_j.
Subtract a proven lower whole-wire fee, default zero (refund all
incumbent bytes). Do NOT use current partial encoded length as a lower
bound: factor cancellation and adaptive component codecs can shrink
it. At a branch, minimum of any available valid dual and independent
per-row box bound remains valid. The latter uses extrema of
∏ r_j^a_ij and clips empirical c1_i/N_i into the resulting exact
q interval, relaxing cross-row sharing. Code is built and checked at
complete leaves; strict candidate gain undergoes actual decode/replay.

Finite acyclic code grammar whose arcs carry nonnegative representative
byte costs and multiplicative feature odds gives a reusable support
oracle. Necessary coverage premise: for every allowed actual code,
there is an accepting path with its exact observed logit vector and
path cost ≤ physical code length. Then directed longest-path DP on
(node, accumulated bytes) computes lower/upper for its support function
under cap. Upper is maximum of summed upper endpoints (independent of
the chosen lower path). Lower predecessor reconstructs a proposal;
actual encoder verifies price and decoded law before acceptance.
Noncanonical longer encodings can coexist with canonical paths; a
cheaper missing actual encoding invalidates coverage, so must include
it or use a separate safe broader relaxation. Record-cap interruption
returns the unrestricted-cost DAG upper after full arc compiler, or
explicit unknown before compilation; no invented best. Logical records,
not hard RSS. Finite DAG O(E*B) worst if integer byte cap B; exact
bounds/bit widths and graph preparation charged. No arbitrary model
scalarization: code fee is the declared full MDL bit price.

Standalone RFA1 fixed reachable map grammar implemented: neutral/uniform
head code and each default+mask path represented. Choose default, charge
tag/default/mask bytes once, then each phase either defaults or pays its
actual primitive varuint pair bytes; the mask is recovered from phase
choices. Explicit OFF covers all-neutral model. This completely covers
canonical standalone RFA1 head wire within supplied phase ratio menus.
It does NOT claim complete coverage of cheaper RFG/RFC adaptive codec
alternatives. Use actual full adaptive code B&B or a complete union
grammar for those.

Rational anchors give finite signed rational-exponent log factor forms.
Directed log2 intervals per positive integer base (reused audited
certified_log_accumulation) and exact denominator clearing + gcd
comparison only in ambiguous cases. Precision derives from total
coefficient rounding radius <1 bit (physical byte fee integral 8),
no arbitrary epsilon cutoff. Any requested finite precision remains
sound. Exact comparisons/deadlines are atomic; arbitrary numerator,
denominator, and gcd work may grow. Cap/frontier omissions get recorded
upper; no false optimum. Exact replay is the consumer-specific
independent callback, and callers must supply actual causal row
construction, legal complete encoder, and actual decoded replay.

One optional relaxation proposal loop uses floating conditional gradient
from the current virtual logit/cost point. Actual oracle path gives
direction and curvature bound |d²Φ/dt²|≤ Σ N_i(Δz_i)^2/4 in log2
coordinates (ln2<1). Step min(1,d/C) if estimated d>0 derives from
this bound, not tuning. FP virtual coordinates produce rational
Bernoulli anchors; ALL upper bounds and actual improvements are exact
directed/decoded, regardless FP inaccuracies. Stop at certified closure,
no positive/progressing FP direction, or explicit budget. A convex
relaxation can keep a gap even at exact discrete winner, so do not
continue indefinitely; finite branch-and-bound is authority.

## Evidence

Independent controlled source-only execution in read-only cloud, through
in-memory Python module. 729 exact dual/partial/row-box comparisons,
all 9 RFG wire/law checks; singleton obstruction and exact complete
optimum above. Already matched empirical row certifies zero gain at
root with no wire encoding. Node cap0 reports unresolved bound.
Initial full control process .2404 s, peak RSS 24,444 KiB, excluding
executor startup; later isolated controls exercised additionally:
- Actual RFA1 head grammar: 81 ratio assignments, 31 nodes, 59 arcs,
  exact physical cap 12 B from shortest nonempty actual menu. Counts
  scaled analytically to exercise a non-OFF linear support. Complete
  38 records/44 updates, interval [4,4] bits; candidate actual 12B.
  Record cap1 unresolved upper 56 bits, not a claimed optimum.
  Directed DP .00130 s plus source graph/lookup/controls.
- Convex pricing on the actual 9-word RFG grammar found exact discrete
  pair in second support round, but after 9 declared proposal rounds
  retained upper 68689/4096 ≈16.7698 bits vs actual .22249bits:
  unresolved relaxation, no false certificate. Process .0339s loop.
  Finite exact B&B is notably stronger on this tiny case; do not claim
  a relaxation runtime advantage or extrapolate to raw data.

Controls were run incrementally to exercise new code. No old source
read, no natural fit, no repeated test. Next decision: only if another
source is prospectively authorized and strong frozen base available,
use native effective rows, a jointly offered small register/interaction
menu, code grammar/linear upper admission and actual complete causal
replay. Compare same full code/time cap with strong static reinvestment
and nonrecurrent factor bank. Larger raw quality/reasoning remains open.

