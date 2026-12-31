# Robust full cost to a correct answer: exact distributional criterion and selector

## Purpose and prior art

The project asks for lower full training/generation cost at comparable reasoning correctness, not just smaller weights, byte NLL, or bytes/s. Across current experiments, paid raw likelihood often improved while free exact answers did not; an arbitrary raw prompt may also admit multiple equivalent correct answer strings. This note formalizes the missing comparison target and links prior pathwise low-bit probability certificates to resource selection without inventing a distribution of correctness events.

Classical independent-restart expected runtime is established (Luby, Sinclair and Zuckerman, IPL 1993, DOI 10.1016/0020-0190(93)90029-9; author PDF https://www.cs.utexas.edu/~diz/pubs/speedup.pdf, section 2). Linear-fractional parametric optimization is established (Dinkelbach, Management Science 1967 DOI 10.1287/mnsc.13.7.492). The finite mixture selector below is a zero-sum matrix LP. No priority is claimed for these tools. The synthesis is the sharp cost/probability-domination contract, semantic projection, and its implications for exact low-bit state representations and unknown verifier cost.

## 1. Exact necessary and sufficient universal comparison

Fix a query, two proper stopped output laws P,Q on a common measurable answer/outcome space, and the same external sound verifier contract. Include a failure outcome for a capped or invalid attempt. For each model, a *trial* is a full reset and independent execution (fresh randomness), with all repeated costs from prompt prefill, state, decoding, checks and failure processing included. Within a trial the nonnegative cost C may be arbitrarily correlated with the emitted output and with success. Let 0 < μ_P,μ_Q <∞ be their respective full expected trial costs in one declared scalar unit. Let A be the event of a correct answer (or a measurable verifier acceptance probability in [0,1] implemented by independent randomness). The correctness event must have P(A)>0 for finite incumbent cost.

Run iid reset trials until first success. The expected total cost after setup is exactly

  E_P(A)=μ_P/P(A),   E_Q(A)=μ_Q/Q(A).

If Q(A)=0, its cost is infinite (for μ_Q>0). Indeed, the event that trial i is reached depends only on preceding failed trials, independent of the joint (cost,outcome) of trial i. Tonelli gives Σ μ(1−p)^(i−1)=μ/p. No assumption that cost is independent of *its own* output. This is not the cost conditional on a successful trial; failures are charged. It assumes complete trials or a fixed (possibly output-dependent) abort/cap included in the observed trial law, and subadditive work/parallel schedules are not inferred.

For EVERY measurable A with P(A)>0,

  E_Q(A) ≤ E_P(A)  iff  Q(A) ≥ (μ_Q/μ_P) P(A).

Equivalently the signed measure Q−(μ_Q/μ_P)P is nonnegative. Let λ* = inf_{A:P(A)>0} Q(A)/P(A). Then the best worst-event efficiency factor is exactly

  inf_A E_P(A)/E_Q(A) = λ* μ_P/μ_Q.

On a countable alphabet λ* = inf_{x:p(x)>0} q(x)/p(x), since every event ratio is a P-conditional weighted mean; a single outcome attains or approaches the infimum. On general measurable spaces λ* is the P-essential infimum of the density of the absolutely-continuous part of Q wrt P. This is a sharp robust criterion, not a mere sufficient bound. An event chosen adversarially certifies necessity; there is no invented correctness prior. In particular λ*≤1 (take all outcomes); universal improvement is impossible if mean trial cost is higher. If P(A)=0, this says nothing about a new model that genuinely solves an otherwise impossible query.

For a finite declared set of relevant correctness events rather than all measurable A, use the minimum of their actual probability ratios; universal domination may be much too strong for the actual task. This is the correct quantifier difference. Likewise for deterministic generated answers, an actually verified correct answer can be compared directly, without stochastic repeats; generic stochastic dominance does not improve greedy output identity.

## 2. Answer equivalence and stopping projection

Let F map a complete stopped raw transcript into the intended answer value/class, including explicit failure. If verifier correctness depends only on F, apply the preceding iff to P_F,Q_F, their pushforward laws. Any Q≥λ P on raw outcomes implies Q_F≥λ P_F; the best projected λ can strictly improve. In general, a raw string MAP, a next-byte greedy path, a latent most-probable derivation, and a most-probable answer class are different decisions. For exact answer Bayes decision under a model, sum *all* equivalent raw transcript masses (if that observer is computable); do not choose a derivation or teacher-supplied answer.

For raw answer X and deterministic answer extractor F, the probability of the observed raw transcript factors as P(F(X)) P(X|F(X)). Hence raw NLL gain can improve only trace formatting while decreasing answer mass. Example: three raw outcomes, first two both correct, P=(1/10,8/10,1/10), Q=(2/10,1/100,79/100). On the first observed reference Q gains 1 bit, but correct class mass falls 0.9→0.21. Full raw likelihood, physical wire, and verified task success are distinct evidence.

At a bounded horizon H, include STOP as absorbing and pad trajectories to H, or use common complete cylinder leaves. Uniform whole-H path domination transfers to any identical causal stopping/abort policy and answer map by summing outcomes; a shared independent policy seed is just product measure. This does not require a per-step conditional comparison. Conversely arbitrary conditioning, selected base factors (nested span providers), differing samplers, or altered stopping policies do not inherit a raw full-stream bound automatically. No claim of finite named output support when a general unbounded evaluator is used. See prior all-future domination undecidability note and finite-horizon compiler for limits.

## 3. Connection to actual low-bit/posterior certificates

Suppose an exact positive transition model and a rounded model share the same raw transition kernel and initial law. Each posterior re-embedding/rounding componentwise dominates the exact posterior it is replacing by λ_t (in that model's current predictive state), or dominates its full predictive cone. Then the already established inductive full-path certificate gives Q_H(w) ≥ (Π_{t<H} λ_t) P_H(w), no final unneeded projection. For a representation with at most K positive support and D tickets, the safe generic λ_t≥(D−K+1)/D comes from k_i=ceil((D−K+1)p_i), allocating the remaining integer tickets. If initial rounding is used, include it too. Approximate quotient row domination introduces extra factors κ_t, as in previous critic notes. Use the product actually certified for *every admissible output path*, not the one measured on teacher-forced reference bytes.

Therefore if μ_Q^U/μ_P^L < λ^L, from justified expected-cost upper/lower and uniform projected-law lower domination, there is strict robust improvement in expected complete cost to any correct-answer event under these trial contracts. If the support/ticket constant deteriorates exponentially with H, the proof may be useless rather than imply no improvement. E.g. illustrative D=256, K=9 fixed support gives (31/32)^(H−1), tiny at H≈1024. This is not an empirical APQ probability estimate. Better task-specific semantic cylinders, matched exact sampling laws, or a tighter certified path ratio may be needed. Do not use a rounded lowbit masking bound on selected ordinary factors if a latent outer path emits/skips other bytes; use the joint nested certificate, or recompute. Exact output-only greedy equivalence and one repeated greedy output do not prove iid sampling-law equality or answer quality.

A root-level whole-trial mixture with incumbent P does not rescue an arbitrary cheap but uncertified sampler R for universal improvement. If Q=wP+(1−w)R and worst-event λ_R=0, then λ_Q=w exactly, while μ_Q/μ_P=w+(1−w)μ_R/μ_P>w for positive cheap-trial cost and w<1. Thus retaining an exact fallback at the beginning of some attempts alone is insufficient. For λ_R>0, λ_Q=w+(1−w)λ_R and robust condition reduces to μ_R≤λ_R μ_P. This is not a no-go for event-specific or adaptive verified policies.

## 4. Exact finite menu selection without an invented answer prior

Let candidate trial arms j have known laws Q_j on the declared projected outcome alphabet and positive known full mean costs μ_j. Choose arm independently each reset trial by probability α_j, no state shared across failed trials. Then Q_α=Σα_j Q_j and μ_α=Σα_j μ_j. Define cost-normalized weights β_j=α_j μ_j/μ_α, which are a simplex; inverse α_j=(β_j/μ_j)/(Σ_i β_i/μ_i). On finite relevant support {x:P(x)>0}, exact best robust efficiency is the LP:

  maximize r
  subject to Σ_j β_j [μ_P Q_j(x)/(μ_j P(x))] ≥ r for every x,
             β_j≥0, Σ_j β_j=1.

Proof: substitute β into λ* μ_P/μ_α; every α corresponds to β and vice versa. The equality is the standard matrix maximin game of trial cost-normalized rates. The dual picks an adversarial distribution over outcomes as a certificate, NOT a claimed prior on real questions. Primal feasible β with lower r and dual feasible worst-outcome weights give exact bounds; if incumbent is included its row equals 1, so optimum ≥1. Strict r>1 certifies improvement. Countable/infinite alphabets need exact separation oracle, certified partial bounds or fallback; observed FIT outputs alone do not represent all possible events.

Complementarity is real: baseline fair over two outcomes at cost1; two arms deterministic one outcome each, cost3/5. Each individually has λ=0; uniform mixture has exactly P at cost3/5 and robust efficiency5/3. Joint provider/architecture selection may therefore matter even if no individual arm dominates. The complete physical code/setup for all resident arms is separate; dynamic arm construction/eviction costs belong in the actual per-trial mean. If preparation differs or expensive mode persists, iid same-cost assumption must be reestablished. Multiple resource dimensions: compare each mean independently; simultaneous no-worse for arbitrary A iff λ*≥max_k μ_Q^k/μ_P^k (for positive baseline coordinates), or enforce those constraints directly in α rather than invent scalar weights. Zero baseline resource requires zero candidate use.

Actual unknown laws/costs: use safe lower Q_j(x), upper μ_j, upper P(x), lower μ_P for a conservative feasible LP; absence of certificate is not failure. Independent bounds may be loose if joint uncertainty correlated; use joint feasible set when known.

## 5. Unknown verifier cost obstruction and finite bounds

Let a_P,a_Q>0 be generation-only expected costs. The same verifier can cost c(x)≥0 depending on emitted raw transcript x (parse/verification length, etc.). Full μ_P=a_P+∫c dP, μ_Q=a_Q+∫c dQ. If both correctness event and verifier cost function are arbitrary, and c can be any nonnegative bounded function of arbitrary size, universal no-worse for all c,A is possible iff

  P=Q as raw outcome measures and a_Q≤a_P.

Necessity: choose c=M·1_B. For P(B)>0 the cost ratio tends to Q(B)/P(B) as M→∞; robust comparison requires Q(A)/P(A)≥Q(B)/P(B) for every A,B with positive incumbent mass. Reverse A,B, and take full Ω to get all ratios1. Null events then equal by complement, so P=Q; c=0 yields generation cost. Sufficiency immediate. Even if correctness events are only on a semantic projection, arbitrary common raw verifier costs retain the raw equality obstruction: constant huge c gives λ_answer≥1, hence answer laws equal; arbitrary c=M·1_B then need Q(B)≤P(B), which implies raw equality. If c is constrained to depend only on the same semantic answer, this exact-equality requirement applies to that projected law instead. This is why vaguely promising arbitrary verification cost cannot establish robust speed advantages.

If actual verifier cost box l(x)≤c(x)≤u(x) is specified, finite-outcome exact worst cost ratio is available. Put A0=a_P+∫l dP, B0=a_Q+∫l dQ, W=u−l. For any r,

  max_c [μ_Q(c)−r μ_P(c)] = B0−r A0 + ∫ W(x)(dQ−r dP)_+(x).

For finite laws the integral is Σ W_x max(0,q_x−r p_x). More generally take densities relative to P+Q. Since A0>0 and bounded integrable W under both laws, the RHS is continuous strictly decreasing and the unique zero is the maximum cost ratio. At optimum include upper cost width precisely where q_x−r p_x>0 (either value at equality). Exact rational finite implementation sorts positive-incumbent outcomes by q/p, always includes P-null/Q-positive widths, and evaluates all prefix choices; monotone threshold means a maximizing prefix exists. No uncertain likelihood or hypothetical cost scale inserted. Universal comparison over allowed costs and success events independently iff λ*≥this maximum ratio (with λ from the appropriate answer law). Correlated restrictions between which verifier can succeed and its cost may permit a tighter joint optimization; this formula intentionally treats independent boxes.

## 6. One-time setup/training and amortization

Let S_P,S_Q be one-time costs before use. Exact one-query criterion for a specified event is S_Q+μ_Q/Q(A) ≤ S_P+μ_P/P(A). For all A it means S_Q−S_P ≤ inf_A [μ_P/P(A)−μ_Q/Q(A)], not just a likelihood ratio. With λ>0 and μ_Q≤λ μ_P, a safe sufficient condition is S_Q−S_P ≤ μ_P−μ_Q/λ (because P(A)≤1); taking A=Ω yields necessary S_Q−S_P≤μ_P−μ_Q. For an actually declared N independent jobs sharing the setup, expected total is S+Σ_i μ_i/p_i, or S/N per job only under that workload. Do not assume an amortization rate, discard failed startup/search, or infer higher GPU throughput from CPU byte/s. Non-iid adaptive attempts with feedback, retained mutable state, parallel trials, hard pathwise budgets, or an unsound external verifier are outside this elementary reset theorem and require their full protocol. If there is no reliable verifier at deployment, these are benchmark/decision-theoretic quantities, not an operational promise to stop at a known correct answer.

## 7. Reproducible source-free exact controls and next decision

Reference `pretrain_critic_robust_correct_cost_20261231.py` uses Python Fraction, finite exact vertex enumeration for primal and dual (small oracle, no scalable LP claim), finite cost-box exact threshold and all corners, independent exact hidden model path/rounding simulation and stopped-answer projection. Run 05:42 UTC in shared cloud CPU, no file/corpus input, all checks PASS: 1,556 all-event + correlated cost renewal comparisons (finite prefix + exact geometric tail), 72 semantic projections, 1,668 verifier box corners /72 maxima, 1 complementary-arm explicit optimum, 30 rational primal-dual optima and 450 trial-mixture grid controls, 400 finite rounded hidden raw word paths and 32 stopped projections. Wall tool command 0.873 sec, test code only; no production throughput.

This is a model-neutral decision contract linking low-bit exact/approximate state certificates, native operator/provider mixtures, and full-resource objective. Existing project empirical evidence has not established a certified whole-model λ and full expected verifier-inclusive cost against a comparable correct-answer baseline. Exact same-law compiled generation can take λ=1 for that law if costs fully matched; rounded/new-model raw NLL gains alone cannot. No 70B/10k token/s claim, no new data, no arbitrary probabilities. Next useful test only when a real matched baseline and actual external correctness observer make event support/cost measurable. No additional unbounded geometry family.
