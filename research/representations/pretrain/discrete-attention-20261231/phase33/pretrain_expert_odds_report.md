# Certified per-state Bayesian expert odds: sufficient runs, bounded-width decisions, actual AEX1

## Decision and scope

AEX1 uses independent persistent latent expert J_q per causal Moore state q with common learned prior tickets, shared exogenous local/global counts, reset at document boundary. Experts alpha>0, beta>=0 (zero or dyadic) and fixed full-support B_q predict

    p_j(y)=(alpha_j B_q(y)+c_q(y)+beta_j C(y))/(alpha_j+n_q+beta_j N).

Old exact projective integers grow with repeated history. Fixed-width truncation or forced forgetting changes semantics. We use exact menu-independent external-count run statistics, outward bounded-mantissa relative odds, decision-specific contrasts, and exact fallback. Compare same three-coefficient sparse readout with unbounded exact integer W as strongest baseline; do not credit the bounded representation with structural sparse-readout gains.

Background (known, not novelty): [Willems, Shtarkov, Tjalkens, Context Tree Weighting](https://www.cs.cmu.edu/~aarti/Class/10704_Fall16/CTW.pdf) and [Bayesian context trees: Modelling and exact inference for discrete time series](https://doi.org/10.1111/rssb.12511) (proper sequential context mixtures), previous project exact signed power-product comparator. Directed arithmetic, rising factorials, Bayesian odds and Azuma are classical. Constructive advance is the actual count-law run quotient, signed factor-range cancellation, paired ratio interval/refinement, correlated per-state priced FIT and AEX1 consumer. No corpus/eval access or paid resource. One manufactured prefix on three frozen CPs and exact finite mathematical controls only. No natural/general speed/quality/GPU claims.

## 1. Exact factorization and menu-independent run statistic

q chosen predictably from observed prefix, and shared local/global counts updated after observed byte, independently of latent expert selection. For a fixed observed path, L_q(j)=product_{t:q_t=q} p_j(y_t); hence L_doc(pi)=product_q sum_j pi_j L_q(j). Adaptive observed routing is valid because each factor depends on only its own latent expert and observed past. Not future-route-conditioned exchangeability. Changing router, base, count semantics or scope boundaries requires correct replay/union semantics.

Choose any full-support reference r (prefer beta=0). rho_qj=L_q(j)/L_q(r); reference1. No prior tickets baked into odds, so zeros in an old prior may open in FIT. Greedy maximizes unnormalized sum_j pi_j rho_qj p_j(y). On same route/expert union/base/cuts, new/old ratio product_q [sum_j pi'_j rho_qj / sum_j pi_j rho_qj] cancels all common reference factors.

At a visit to q, external offsets D=N-n_q and d_y=C(y)-c_q(y) are nondecreasing along relevant visits. Group denominator runs of consecutive local indices k=n_q with same D. Independently for each y, group numerator runs of consecutive local k=c_q(y) at visits observing y with same d_y. A run (local start k, external offset d, length m), plus numerator symbol, stores all needed data, obtained causally.

    alpha B_y+(1+beta)k+beta d
      =(1+beta)[k+(alpha B_y+beta d)/(1+beta)].

Denominator uses B=1 and d=D. Let (x)_m=product_{i=0}^{m-1}(x+i). Numerator and denominator each total n_q factors, so all (1+beta)^n_q cancel exactly:

    L_q(j) = product_num (k+(alpha_j B_y+beta_j d)/(1+beta_j))_m
             / product_den (k+(alpha_j+beta_j D)/(1+beta_j))_m.

Any menu of alpha/beta can be evaluated from the same retained runs. If beta0 use final local counts alone, one run per symbol and denominator conceptually; no external storage needed for beta0-only menu. If future candidates may use beta>0, retain external runs or raw tape. Repeated q-only observations coalesce; worst-case interleaving makes up to 2 n_q retained rows. More substantial than simply compressing each expert's giant product.

Exact cancellation: signed product of rising factors x=k+f, f exact fractional part, represented by integer intervals [k,k+m) with signed multiplicity. Group by f, endpoint difference events, sweep to maximal disjoint nonzero multiplicity runs; remove unit factor1. Cancels overlapping progressions despite different source segmentation. Equal keys prove equal weights; distinct keys may still equal (no converse). Exact fallback for x=A/B computes product of A+iB by integer product tree divided by B^m, then signed powers. Expanded bit-length upper bound uses m*bit_length(A+(m−1)B), m*bit_length(B), multiplied by abs(multiplicity) and summed by sign. Exact source ranges/overlap/gcd work charged; do not mistake this for physical time.

Rebind retained statistics to union of old/new alpha-beta experts without raw replay; prior zero tickets for absent members. Code copies run bank and compiles new bounded odds. If external history discarded (all original beta0), new beta>0 needs actual source. Exact projective reset below restricts new menu to previously proven union.

## 2. Paired ratio block enclosures

For odds relative to r, pair corresponding numerator runs (reverse denominator). Need R(a,b,m)=(a)_m/(b)_m, a,b>0. Exact1 for a=b or m0; evaluate m<=2 directly. Define c=(m-1)/2, k=floor(m/2), z=a(a+m-1)/[b(b+m-1)], r=(a+c)/(b+c). Since g(t)=ln(a+t)-ln(b+t) has second derivative of fixed sign, g(t)+g(m-1-t) lies between endpoint-pair and center-pair values. Thus

    min(z,r²)^k r^(m mod 2) <= R(a,b,m)
                              <= max(z,r²)^k r^(m mod 2).

Exact rational powers; no gamma approximation. Coarse block or recursive half split. For target tau=2^-p, split if k*(max/min-1)>tau. If kδ<=tau<1, binomial series (1+δ)^k<=1/(1-kδ), so requested per-block shape uncertainty follows precision (not arbitrary epsilon). Worst case may require all factors or exact expansion.

## 3. Directed odds intervals and adaptive precision

Positive endpoint m*2^e, m unsigned at most p bits, explicit signed binary exponent. Normalize positives to p bits, outward down/up. Exact rational conversion via bit lengths and quotient/remainder; addition aligns smaller mantissa to larger exponent with directed lost-bit rounding (if shift exceeds width, handle in constant limb space), multiplication uses two mantissas, division small exact mantissa ratio plus exponent difference. Compare top-bit exponents first; equal top-bit exponent implies shift bounded by actual mantissa widths. Zero exact. Monotonicity of positive operations proves containment; no underflow, even exponent gaps2e9. Source rational conversion and actual exponent *bit length* still cost. Single directed rounding relative error <=2^(1-p), errors can accumulate on long sequences: no theorem fixed p always sufficient. For fixed parameters/base, local factor bits O(log N) plus constants, exponent magnitude bounded by sum local log-ratio bounds, storage O(log N+log input size). Run history/shared count/base storage separate.

Update only visited q after observing y by multiplying rho_j box by exact p_j/p_r (reference1, neutral factor1 skips). On uncertain decision, build exact overlap keys, group equal odds and intersect boxes, combine coefficients first. Try coarse paired-run rebuild, intersect with existing valid box; if needed double p (less than2 times first sufficient width) and refine blocks to target2^-p. Actual expanded product bit bound and abstract schoolbook-width work estimate gate further interval attempts; if width or work no longer advantageous, exact fallback. This is operation-cost heuristic, not physical wall/RAM certificate. A hard limit forbidding fallback must return unresolved, not silently modify model. No small posterior expert permanently pruned. Fixed-p certified fast path does not assert constant total memory: counters, runs, exponents, copies, caches, base/count state, source rational conversions all charged.

## 4. Exact greedy, concentration, and worst-case obstruction

Contrast for y vs z: S=sum_j pi_j rho_j[p_j(y)-p_j(z)]. Split signed coefficients, bound positive and negative sums, compare. Group equal exact odds before contrast when needed. Provisional winner by guaranteed lower score, if rival certified better replace it (strict true improvement or smaller-ID tie), then compare remaining rivals; strict needed against smaller-ID, weak nonnegative enough vs larger-ID. Otherwise adaptive refinement/exact fallback (never false tie). Deterministic posterior-margin certificate: if one expert j favorite y has margin m_j>0 and pi_j rho_j m_j > sum_{k!=j} pi_k rho_k, exact mixture winner y because other contrasts >=−1. Equivalent posterior mass >1/(1+m_j); actual shared contrast often tighter.

A conditional probabilistic explanation, not typical-language prediction: under true data-generating expert j, per-visit conditional log-likelihood-ratio expectation relative k >=delta_t (conditional KL), centered increments abs<=b_t, Azuma-Hoeffding gives Pr[sum log(p_j/p_k)<sum delta_t−s] <= exp(−s²/(2 sum b_t²)). Rival odds bounded by prior ratio times exp(−sum delta+s) on that event. If total rivals below current margin, exact concentration certificate works; requires actual predictive gap/bounds, no made-up probabilities, margins may shrink. Posterior concentration alone does not permit permanent forgetting.

Generic lower bound: fixed two Bernoulli experts likelihood ratio2 on 0,1/2 on1, odds2^(#0−#1), reversible. Prefixes0^(2i) must all distinguished; common continuation1^(2i+1) gives lower odds<1 vs higher>1, different exact greedy. Omega(log horizon) bits, signed count attains. This includes accessible counts, not extra memory proof.

Stronger generic additional-state lower: publicly fixed schedule of n distinct primes P_i; expert A p(0)=P_i/(1+P_i), B p(0)=1/(1+P_i), mirrored 1. Even n prefixes with n/2 zeros have same observed counts/time but pairwise distinct products P_i^{±1}. Repeat public schedule, choose common continuation inverting higher-odds prefix. Higher becomes1, lower<1; next opposed Bernoulli predictions and smallest-ID tie separate. Thus exact decision without accessible raw tape distinguishes binomial(n,n/2) states, >=n−log2(n+1) additional bits beyond common counts. Uses n distinct factors, not a lower bound for a fixed tiny dictionary or specific alpha-beta law. Rewindable raw history can substitute replay cost; not free.

Actual alpha-beta count-only failure: uniform binary B, expert0 alpha1 beta0, expert1 alpha1 beta1. Route qA,qB,qA,qB; outcomes(0,0,0,1) vs(0,1,0,0) same local/global counts, qA odds expert1/expert0=7/6 vs5/6. Continue five 1s at qB. qA expert probabilities identical across histories: expert0 p0=5/6, expert1 p0=11/24; prior (1/9,8/9) yields greedy1 vs0. Exact control. General K qB visits between two qA zeroes, m zeros in middle and complementary K-symbol qB block afterward, same final counts, qA odds r_m=(4m+10)/(3K+9). Restrict m to ceil(K/4)..floor(3K/4). With fixed pi0/pi1=1/4, expert0 contrast2/3. Common future qB-only observations can make expert1 contrast arbitrarily close to any desired value in (−1,1) while leaving qA odds unchanged; pick contrast near −1/(6 r*) for r* strictly between any two r_m>1/3. Distinguishes all these histories, Omega(log K) additional bits for actual fixed library with unrestricted continuation. No linear lower claim for this subclass, no representation-specific impossibility extrapolation.

Exact conditional reset: if all odds on this fixed union return **exactly to1**, posterior is prior; future factors depend only retained actual counts/route. Erase prior projective odds runs and start new runs at actual local counts (not restarting counts). Proven by point boxes1, empty exact product keys, or optional exact expansion. Preserves relative FIT for any prior over same union; common absolute reference likelihood discarded (retain separately if needed), new expert outside reset union must replay. True document reset separately restarts counts. Zero-likelihood expert (outside assumed positive B scope) cannot revive within persistent latent model; merely small mass can. Future exact observational equivalence can justify merging, current same predictions alone not enough. Tested 1024 q-only observations alpha1 beta0 vs alpha2 beta1 (effective alpha same), 3 runs discarded, actual count kept, later interleaving matches unrestarted.

## 5. Correlated per-state FIT interval and exact global acceptance

Same retained route, prior old b/new a, odds boxes w_j∈[l_j,u_j]>0. Ratio R=(sum a_j w_j)/(sum b_j w_j). Group equal odds, if a_j=r b_j on all groups ratio exactly r. Otherwise max/min over box occurs at sorted threshold vertices: at max ratio v, maximizing sum(a_j−v b_j)w_j gives0; positive term use upper, negative lower. Sort a_j/b_j, b=0,a>0 infinite, a=b=0 ignored. At most J+1 vertices: max low before split/high after; min high before/low after. Positive prefix/suffix numerator+denominator sums give O(J) post-sort evaluation, outward arithmetic avoids giant exponent subtraction. This is sound correlated enclosure, not separate independent N/D intervals. Input box itself may be loose; no claim actual posterior extremizers independent.

Product of state ratio boxes vs explicit dyadic threshold2^actual_delta_bits. Lower>threshold strictly accept, upper<=threshold reject. If unresolved refine widest relative-uncertainty state only (ranking heuristic), possibly raise global mantissa. Exact proportional or point dyadic ratios need no expert expansion. Final exact power comparator over per-state ratios, dyadic point represented by mantissa + exponent, no giant aggregate rational. Priors can have zero tickets on candidate union; positive expert evidence because full-support alpha>0,B>0. No forced scoring of incompatible router/library histories. Actual code price supplied; resource feasibility separate.

## 6. AEX1 exact sparse consumer

For d_j=alpha_j+n+beta_j N, W_j=pi_j rho_j,

    S_y=A B_q(y)+L c_q(y)+G C(y),
    A=sum W_j alpha_j/d_j, L=sum W_j/d_j, G=sum W_j beta_j/d_j.

A,L positive, G nonnegative. Candidate set all locally observed symbols, globally observed if any active beta>0, plus highest base-probability symbol outside union (tie smallest ID). Other unseen scores proportional to B, so no loss. Three shared coefficient sums, not J×256 rational predictions; compare 3-term contrast with directed boxes, then tighter shared-expert coefficient contrast if needed, group/refine/exact fallback. Exact whole vector separately expands odds, normalizes coefficients by sum W, common integer denominator; same fractions regardless integer gauge. AEX1 frame IAC1+CGM1+AEX1, same Moore/BOS/transitions and priors, actual Bnum/2^64. Default p64 from base width, configurable. Exact small point odds already fitting p bits use direct read. Adapter `step()` does certified greedy then observe, `exact()` explicit potentially large full law. No silent approximate decoder.

Strongest exact comparator `ExactNative`: original integer projective W and gcd-normalized update. For each expert dyadic scale s=max(0,-a,-b), integer U=2^(a+s), V=0 or2^(b+s), D=U+(n<<s)+V N. Let M=lcm(D_j), scale_j=w_j M/D_j. Integer coefficients A=sum scale_j U_j, L=sum scale_j 2^(64+s_j), G=sum scale_j (V_j<<64). Score A Bnum_y+L c_y+G C_y, denominator sum(w_j) M 2^64. Update w_j times corresponding observed numerator times M/D_j, then common gcd, exactly original W. Same candidate set, no dense law requirement. This is the fair execution baseline; bounded mantissa reduces odds width, not automatically CPU speed.

## 7. Verified controls and costs

Generic controls: 1000 directed arithmetic cells and exponent gap2e9, 400 paired-ratio block enclosures, 3052 exact run/online odds comparisons, 844 causal greedy (121 margin,714 contrast,9 grouped), separate exact tie fallback. 240 strict priced FIT (178 bounded,21 grouped,41 adaptive), 4260 literal fractional box vertices. Exact price tie rejects, explicit huge price1e8 bits no giant shift. Same-count distinct greedy witness, new union rebind vs raw reference before reset, refused outside union after reset, 1024-visit reset. No data.

Actual three immutable CPs (hashes JSON), 756 states each, bytes7424/7431/7447, experts5/6/8. Single preregistered synthesized192-byte stream (bytes i%7 for 96, 64 spaces, bytes0..31), then one exact generated step. Prefix193 greedy decisions each match original, 5×full256 exact probability checks each including reset. 8 visited states. Native candidate counts1413/1937/1937 vs49408 dense symbols. Bounded greedy never needs refinement or exact expansion (fresh/small exact reads10/8/8; bounded183/185/185); explicit four full-law probes account recorded exact expansions. Max mantissa64, explicit exponent bits8/8/9; original projective integers4108/5904/11242 bits. Run rows0/50/50, shared actual counts separate. This is not total RAM proof: reference uses dense local counts (original sparse Counters), base rows/order cached per q, run metadata, exact fallback/workspaces and integer source conversions additional. Worst-case run rows<=2n, each O(log N) integer bits; flat beta0 no external history. O(J) online odds updates; ordinary greedy 3 coefficient sums plus sparse candidates; worst-case dense alphabet/shared expert contrasts and exact fallback. Prefix length small, no natural quality/typical posterior occupancy. Physical resource stop must refuse unresolved, not pretend a fixed p guarantee.

Scoped CPU greedy+observe timings (seconds; source table compilation separately recorded; explicit full-law checks outside timing):
* original dense AEX1: .619 / .925 / 1.847;
* bounded native: .754 / 1.224 / 1.396;
* **matched exact sparse integer**: .0782 / .1259 / .2251.
The matched integer comparator preserves exact W after each193 observation and all tested full laws. Thus sparse 3-coefficient contraction yields substantial reference CPU improvement (~7–8× vs old dense) on this synthetic stream, while bounded Python arithmetic is slower (~6–10× than matched exact sparse). Use ExactNative for such current workload; bounded representation is a certified width/memory alternative for histories/hardware where large W limbs are unaffordable, not proven throughput improvement. Actual physical memory/time crossover must be measured, not inferred from width alone. One same-manufactured-stream stronger matched control necessary to distinguish mechanisms, no real corpus reopened. Single-call timings, no GPU claim. Full input setup, cache, source count generation and rational limbs explicitly matter.

Files/modules:
- expert_dyadic.py = pretrain_expert_odds_dyadic.py
- expert_runs.py = pretrain_expert_odds_runs.py
- expert_odds.py = pretrain_expert_odds_state.py
- expert_test.py = pretrain_expert_odds_test.py and _check.json.
- expert_aex.py = pretrain_expert_odds_aex.py (bounded and ExactNative)
- expert_aex_test.py = pretrain_expert_odds_aex_test.py / _aex_check.json
- expert_aex_matched_test.py = pretrain_expert_odds_aex_matched_test.py / _aex_matched_check.json.
Dependencies mixture_power.py from pretrain_program_mixture_power.py and existing exact qrnn.py, actual root expert_mixture_deploy.py/integer_attention_deploy.py/shared_decode.py. Generic tests require no data. Actual CP files are root frozen binary inputs; hashes pinned in results, no raw data.
