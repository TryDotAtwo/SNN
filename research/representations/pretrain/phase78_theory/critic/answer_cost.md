# Correct-answer resource objective and a certified proper reserve

**Scope.** A proper raw generation law and its observed log likelihood do not by themselves bound the physical cost to a correct answer, even on a finite known answer bank. The results below use an explicitly declared oracle-verification contract where stated. They do not assume that correctness can actually be checked at deployment. They apply to arbitrary proper semantic emitters and arbitrary positive causal background paths; no corpus, heldout replay, new fit, or wall-time claim.

## 1. Bayes decision differs between log loss and oracle retry cost

Let \(Y\) be a finite answer alphabet whose elements are disjoint complete raw cylinders. Conditional on one public input, let \(r_y\) be the true target distribution (or a declared empirical frequency law). A proper model emits \(y\) with probability \(q_y\). Independent draws, verified by an infallible oracle, have conditional mean attempts \(1/q_y\) to hit the correct \(y\), including infinity at \(q_y=0\) if \(r_y>0\). Hence expected attempts are \(\sum_y r_y/q_y\), not \(1/\sum_y r_yq_y\).

By Cauchy–Schwarz,
\[
\left(\sum_{r_y>0}\sqrt{r_y}\right)^2
\le \left(\sum_y q_y\right)\left(\sum_{r_y>0}r_y/q_y\right).
\]
Equality for a proper row is attained at \(q_y=\sqrt{r_y}/\sum_z\sqrt{r_z}\), with zero on unobserved true support. This is the exact Bayes action for the declared attempt loss; it is generally NOT the log-loss optimum \(q=r\). In particular expected iid oracle attempts under \(q=r\) equal the number of positive target classes, regardless of their imbalance. The square-root rule is a decision distribution, not a strictly proper probability report of the true law.

If a fixed nonnegative background submeasure has answer masses \(a_y\), a native arm contributes \(gq_y\) with \(g>0,\sum q=1,\sum a+g\le1\). Minimize \(\sum r_y/(a_y+gq_y)\) over the proper row. For \(r_y>0\) the objective is convex wherever finite. Writing \(p_y=a_y+gq_y\), the exact KKT solution is
\[
p_y=\max\{a_y,\sqrt{r_y/\lambda}\},\qquad
\sum_y p_y=\sum_y a_y+g,
\]
with \(\lambda>0\) chosen by monotonicity (zero-frequency rows keep their floor). Positive target frequencies and \(g>0\) give existence of the scalar solution; the finite positive support fixes it uniquely. This does not impose a floor on actual stochastic syntax availability; \(a,g\) must be the real exposed submeasure of the given prompt.

For K shared categorical rows with arbitrary target-knowing oracle routing and observed counts \(n_y>0\), the exact optimistic total oracle-attempt optimum is
\[
\min_{|\mathcal P|\le K}\sum_{G\in\mathcal P}
\left(\sum_{y\in G}\sqrt{n_y}\right)^2.
\]
Indeed for fixed rows the best routing selects the highest probability for each target label; assigning each label to one maximizing row gives a partition. Conversely optimize a row for its assigned labels using the preceding formula. If one extra common row is fixed at \(b\), its assigned group contributes \(\sum_{y\in G}n_y/b_y\). This matches the same shared-readout contract's entropy partition formula for log loss, but uses a different task objective. An unrestricted input-dependent background or input-specific extra rows are outside this bottleneck.

For a finite cap \(k\ge1\), successful iid oracle generation has probability \(S_k(p)=1-(1-p)^k\), and the expected number of attempts, stopping at first success or the cap, is \(T_k(p)=\sum_{j=0}^{k-1}(1-p)^j\). On \([0,1]\), \(S_k\) is nondecreasing concave, \(T_k\) nonincreasing convex. Average these functions per case, not after averaging probabilities. Under affine proper probability exposure, one can optimize convex expected capped cost or minimize cost at a prescribed aggregate success bound by convex optimization (raw NLL is a distinct convex objective wherever probabilities are positive). No arbitrary scalar preference between quality, code, and physical time is required; use a declared cap or Pareto comparison.

## 2. Certified prior reserve and whole-raw likelihood tradeoff

Consider any fixed causal raw renewal/latent event model with nonnegative path masses. At an actual semantic onset its proper native conditional word law is \(Q_h\). Replace it by the proper mixture
\[
Q_h'=(1-\gamma_h)Q_h+\gamma_h B_h,\qquad 0\le\gamma_h<1,
\]
where \(B_h\) is a proper reserve over the declared complete answer words. The gate, other events, latent effects and future background updates retain their original contracts. If the native emission outcome itself determines a state transition, the reserve must define a proper legal transition for each of its outcomes; the original branch is retained unchanged. All old latent trajectories embed in the new law (mixture origin can be recorded), and each old native factor, including its censored prefix mass, is at least \(1-\gamma_h\) times the corresponding old factor. Thus for an observed positive-probability raw event \(D\),
\[
\frac{P'(D)}{P(D)}
\ge E_{Z\mid D,P}\prod_{j\in \operatorname{native}(Z)}(1-\gamma_{h_j}).
\]
This is an exact lower using the old posterior over actual latent paths. Jensen gives the useful additive log bound
\[
\log_2 P'(D)-\log_2 P(D)
\ge E_{Z\mid D,P}\sum_{j\in\operatorname{native}(Z)}
             \log_2(1-\gamma_{h_j}).
\]
For a fixed common \(\gamma\) this is \(m\log_2(1-\gamma)\), where \(m\) is the old expected number of actual native launches on the matching trajectory, counting a censored native event if present. A simpler uniform bound uses a certified maximum launch count \(A\) and gives \(A\log_2(1-\gamma)\). The direction is correct because the logarithm is nonpositive. Add the actual extra portable reserve code fee separately. No hard segmentation or average boundary probability substitutes for that posterior count. This bound says the maximum loss of inserting a reserve, not that the reserve strictly improves NLL or pays for its code.

Suppose at a fresh prompt the actual posterior boundary mass is at least \(a>0\); in every compatible boundary state the native gate is at least \(g>0\), and reserve \(B_h\) gives each complete answer \(y\) in a declared bank probability at least \(b_y>0\). The same raw first-hit event convention must hold, with disjoint complete cylinders and valid terminal spellings. Then any bank gold has unconditional correct raw cylinder lower
\[
p_y'\ge a\,g\,\gamma\, b_y.
\]
Pending ordinary paths and all other mixture branches are nonnegative and not discarded. If \(b_{\min}=\min_y b_y\), the worst-case independent oracle retry mean for a bank gold is at most \(1/(a g\gamma b_{\min})\). A requested per-case bound \(R\) yields the sufficient reserve requirement \(\gamma\ge1/(R a g b_{\min})\), if feasible below one within the code/precision contract. Uniform \(b\) gives a simple bound; any actual learned positive common prior is allowed. Choose feasible \(\gamma\) and physical encoding by the real constraint, not an arbitrary small floor. If boundary mass can approach zero, an average boundary lower does not establish this guarantee. A synchronizing marker or exact per-prompt lower may be needed. No assertion for OOV correct words or missing generator support.

For exactly one prospective native launch at the prompt and fixed complete-word exposure, correct cylinder probabilities are affine in \(\gamma\), so expected reciprocal, capped attempts and raw NLL are convex in this scalar; capped success is concave. Exact finite dyadic choices can be compared with actual wire and directed arithmetic; within a continuous convex interval use monotone derivative/bracket and neighboring grid points, preserving larger actual fees/tariff breaks. When multiple latent launches change future mixture factors, the scalar law can instead be a higher polynomial/rational expression: no universal convexity of whole-stream likelihood is claimed. The posterior Jensen lower above still applies.

## 3. Consumer choice and the limits of the oracle metric

The very large iid retry mean of a concentrated model can come from a few tiny correct cylinders even when mean correct probability and one-shot accuracy improve. It does not lower-bound *all* possible consumers. In a finite known answer bank, a deterministic without-replacement guess list has at most the bank size attempts if an infallible oracle exists and the correct answer is in the bank. Under a declared target prior \(r\) and positive fixed verification/emission costs \(c_y\), the optimal complete guess order is nonincreasing \(r_y/c_y\): exchanging adjacent \(i,j\) changes expected cost by \(c_i r_j-c_j r_i\), after common unaffected prefix factors. With equal costs this is descending \(r\). Ranking by the model's \(q\) is only Bayes optimal if \(q\) is the actual decision prior; empirical performance must be evaluated. An unknown or unrestricted raw completion space and no verifier are other contracts.

For a known bank and directed per-word cylinders, exact gold rank bounds need no additional probability replay if the per-case scores already exist. Count competitors guaranteed above gold (lower competitor > upper gold), or possibly above (upper competitor ≥ lower gold), refining equalities by the declared deterministic tie order. These give lower/upper ranks, hence certified top-k bounds and capped rank-oracle attempt intervals. Do not reconstruct these from aggregate mean probabilities or rerun a frozen panel to accommodate an after-the-fact protocol.

For unrestricted first-hit mode, a certified unique known-bank winner with lower cylinder \(L\) need only beat the outside-bank mass upper \(1-\sum_{\rm bank}l_y\), not necessarily \(1/2\): all disjoint complete answers outside the bank are at most the remaining total mass. Every-byte greedy mode is a separate trie-prefix condition. Neither known-bank MAP nor oracle retry experiments alone establish correct generation with no verifier.

Actual deployment without a correctness oracle uses one-shot output or a separately justified consumer. Actual physical expected cost also depends on prefix preparation, generated lengths, verification cost and retry/state reuse; multiplying mean attempts by a convenient fixed time is not a full resource measurement absent those contracts. Log loss, code bytes, measured full time, one-shot accuracy, and oracle costs are separate coordinates. The proofs motivate future prospectively frozen tail-aware comparison; they do not license changing a model after observing its heldout errors.

## 4. Include variable physical attempt cost, not just count

Assume independent fresh attempts from one proper finite row \(q\), where an attempt emitting word \(w\) has finite positive conditional mean physical cost \(c_w\) (generation and verification, in a declared common resource unit). Costs/words of distinct fresh attempts are independent conditional the public input; the attempt cost may depend on its own word, but not on the unknown true target. For target \(y\) and an oracle stopping at first correct word, the renewal equation is
\[
E[T_y]=C(q)+(1-q_y)E[T_y],\qquad C(q)=\sum_w q_wc_w.
\]
The cost of the successful attempt is included in \(C(q)\); no independence of cost and success within an attempt is needed. For \(q_y>0\), expected total cost is \(C(q)/q_y\), and for required zero probability it is infinite. Therefore
\[
 E_{Y\sim r}T_Y
 =\left(\sum_w q_wc_w\right)\left(\sum_y r_y/q_y\right)
 \ge\left(\sum_y\sqrt{r_yc_y}\right)^2.
\]
Equality by Cauchy–Schwarz is attained at \(q_y\propto \sqrt{r_y/c_y}\) on positive target support. The earlier square-root count formula is the special equal-cost case. For arbitrary outside-bank outputs with positive costs, an unconstrained optimum places zero there, which need not be an admissible proper full raw model with positive fallback; the theorem is a lower/optimistic decision objective under the stated menu.

With cap \(k\), expected physical cost until hit or cap is exactly \(C(q)\sum_{j=0}^{k-1}(1-q_y)^j\); the probability previous trials failed factors independently of the current trial cost. Averaging the target gives \(C(q)\sum_y r_yT_k(q_y)\), which is not automatically convex just because \(T_k\) is convex. The convex statement in §1 concerns **attempt count or a fixed common per-attempt cost**, not this variable-cost product. A reusable input/prefix setup cost is paid once, separately. Target-dependent verification prices and stateful or non-iid retries require their actual joint resource laws, not this scalar formula.

## Conditional log-loss alone: sharp capped success and no finite retry guarantee (31 December, 16:39 UTC)

Let (p\) denote the actual probability of the correct complete raw answer cylinder for a sampled prompt/target, under a declared prefix-free first-hit contract. All expectations below are over the specified prompt/target population and the retries are fresh i.i.d. draws conditional on it. Suppose (L=E[-\log_2 p]<\infty\). Jensen gives (E p\ge 2^{-L}\). If a decoder returns an exact unrestricted modal answer, then every error requires (p\le 1/2\), so its error rate is at most (\min(1,L)\) by Markov. The same implication holds for raw greedy decoding under the first-hit contract, since a complete correct cylinder of mass greater than a half strictly dominates every divergence at every prefix. This is not a bound on a consumer that refuses or uses a different stopping contract.

No finite upper on (E[1/p]\) follows from any fixed (L>0\): assign mass (L/M\) to (p=2^{-M}\), the rest to (p=1\), for (M\ge L\), and let (M\to\infty\). The mean NLL remains (L\), while expected oracle attempts diverge. If strict positivity of competing outcomes is required, use (p<1\) arbitrarily close to one and adjust the two masses. Even genuinely small mean conditional NLL is thus not an unconditional expected correct-answer time certificate.

There is a sharp lower bound for any fixed integer cap (k\ge1\). Put (x=-\log_2 p\), (f_k(x)=1-(1-2^{-x})^k\). The least population mean success (E f_k(x)\) at fixed mean (L\) is the lower convex envelope of (f_k\) evaluated at (L\). For (k=1\), this is (2^{-L}\). For (k>1\), let (y_*>0\) be the unique positive root (e^{y_*}=1+ky_*\), set (x_*=y_*/\ln 2\). The envelope is

* (1-(1-2^{-x_*})^k L/x_*\) for (0\le L\le x_*\);
* (f_k(L)\) for (L\ge x_*\).

Proof: for (x>0\), with (c=\ln2\) and (p=e^{-cx}\), (f'_k=-kc p(1-p)^{k-1}\), (f''_k=kc^2p(1-p)^{k-2}(1-kp)\). Thus curvature changes once at (x=\log_2 k\). The secant slope ((f_k(x)-1)/x\) has derivative with sign (1-p-kcxp\), equivalently (e^{cx}-1-kcx\), which is negative before the unique positive root and positive after. This root lies beyond the inflection ((k-1-k\ln k<0\)). Hence the tangent/chord from ((0,1)\) to ((x_*,f_k(x_*))\) lies below the graph; joining to the convex tail gives a convex minorant. It is greatest because any convex minorant lies below this chord on its interval and below the graph elsewhere. Jensen then yields the bound; a two-point law on (0,x_*\) realizes it below (x_*\), and the constant (x=L\) realizes it above. Under strictly positive noncorrect support, boundary cases are infima by approximation. Direct per-case cylinder evaluation is stronger than this NLL-only bound when available.

For declared jointly observed prompt/answer variables (X,Y\), the KL chain identity in bits is (D(D_{XY}||P_{XY})=D(D_X||P_X)+E_{D_X}D(D_{Y|X}||P_{Y|X})\). If the correct complete answer is deterministic under (D\), the last term is its actual expected conditional answer NLL (with invalid outputs included as other outcomes under (P\)). A whole raw-tape NLL gain against a learned comparator is not this conditional KL and cannot be substituted into these bounds without a justified joint law/framing and a conditional attribution. In a continuous observed tape, when the actual target occupies offsets ([i,j)\), its raw cylinder probability is exactly the prefix marginal ratio (P(w_{<j})/P(w_{<i})\), provided both include all strict pending events; if masses are kept relative to a reference, multiply by the corresponding reference prefix ratio. No fresh-prompt reset is licensed by an evaluator-only target offset. This calculation is teacher-forced likelihood, not measured generation latency.
