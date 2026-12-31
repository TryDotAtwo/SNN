# Exact Bayesian count memory: endogenous routing, hierarchical base, finite concentration and reset selection

Scope: generic normalized finite-alphabet causal predictor, no raw corpus, no tuning or performance claim. A state can be any learned deterministic causal representation, grammar object or program address. Given **fixed common observed routing**, these results optimize its relative memory/base mass and select among declared proper adaptation laws. They are not a theorem that the state representation, Dirichlet exchangeability, or changepoint prior is correct for language. Actual state acquisition, codebook and hardware cost remain part of the architecture search.

## Decision
Fixed interpolation (p=(1-λ)B+λ,C/N) cannot by itself represent uncertainty from amount of evidence: a single observation and a million observations have the same count proportions. A symmetric global pool also gives false confidence when one state repeats a value. Compare (i) base-only and independent conjugate states, (ii) genuine hierarchical sharing, (iii) mixtures over concentration and/or latent resets. Do not introduce a learned fixed scalar if an exact common sufficient-statistic law is available. The benefit of the more expensive hierarchy is uncertain; the full menu compares actual normalized ordered-path likelihood and actual code price, with a resource-feasibility predicate. The substantive new construction is exact amortization across concentration candidates of the hierarchy's latent table counts, and a shared count read for the hyperparameter posterior, not a renamed pseudo-count rule. No invented corpus prior or resource weights. No data opened. Necessary finite controls below compare independent latent path/table enumerations, not more language benchmarks.

Primary antecedents (not novelty claims): [Teh, Jordan, Beal and Blei, Hierarchical Dirichlet Processes](https://www.cs.columbia.edu/~blei/papers/TehJordanBealBlei2006.pdf) (JASA 2006, hierarchical restaurant/table-count representation); [Minka, Estimating a Dirichlet distribution](https://tminka.github.io/papers/dirichlet/) (fixed-prior evidence and numerical concentration optimization); [Adams and MacKay, Bayesian Online Changepoint Detection](https://arxiv.org/abs/0710.3742) (run-length posterior), [Willems, Shtarkov and Tjalkens, Context Tree Weighting](https://www.cs.cmu.edu/~aarti/Class/10704_Fall16/CTW.pdf) (sequential Bayesian mixture/coding comparison). The present exact finite implementation uses these established probability identities, not a claim that Dirichlet, HDP, or run-length filtering is novel.

## 1. Causal state count law and exact finite selection

At time t, let q_t be chosen before symbol y_t, from past observations or a randomized routing kernel conditionally independent of latent parameters given the observed history. Let theta_q be a state-specific categorical distribution. Conditioned on fixed setup, the joint observed path likelihood factors into routing probabilities independent of theta and the outcome factor

    product_{q,y} theta_q(y)^{C_qy}.

We may therefore omit the common routing factors for model comparison; given the observed prefix, the independent Dirichlet(alpha B_q) posterior is Dirichlet(alpha B_q+C_q). Consequently

    P(y | q,h) = (alpha B_q(y) + C_qy)/(alpha+N_q).

If N_q=0 use B_q. Positive alpha is proper even for zero B entries by restriction to support, with impossible data giving zero likelihood. At alpha=infinity use base only. At alpha=0 use the limit (first sample from B, later from empirical counts); histories violating this limiting model have zero evidence, and the stated off-support conditional extension does not manufacture positive path probability.

No iid state-sequence assumption is required. But **conditioning on the entire future route** is different and need not preserve exchangeability: if the first state is A and the next is A iff the first binary observation was 0, the future route A implies the first symbol was 0. State routing that depends directly on unknown theta, or that changes between compared models on the same prefix, requires its likelihood factor or causal replay. Adaptive routing with legal observed histories and common outcome comparison is the assumption, not unconditional or future-conditioned exchangeability.

Final counts suffice for the ordered-path likelihood

    L(alpha) = product_q [product_y (alpha B_q(y))_{C_qy} / (alpha)_{N_q}],
    (a)_n = a(a+1)...(a+n-1).

There is **no multinomial coefficient**: the observed path is fixed, not an unordered histogram event. The code compiles suffix histograms of counts by each distinct exact B value and denominator group. For each ticket it forms a power product of rational factors and compares exactly using the existing QRNN interval-plus-integer fallback. Infinite alpha uses grouped base factors; zero uses one base factor per visited homogeneous state, and zero evidence if any state has two distinct outcomes. If the causal base B_t itself changes but is fixed as a function of the observed prefix across alpha candidates, the proper factors (b alpha+c)/(alpha+n) can still be grouped by realized (b,c,n), but final counts alone no longer suffice and this is not generally a static Dirichlet marginal.

Given declared finite integer tickets t=0,...,D, one possible codec parameterization is alpha=A t/(D-t), with D denoting infinity. A is a supplied positive scale in count units, not selected arbitrarily here. The optimum over the finite menu maximizes L times 2^{-actual wire bits} subject to actual resource feasibility. If A, D, state features, base, or adaptation law are learned, their code/selection prices also count. No replacement of physical time or memory by arbitrary bits. Exact comparison is not a claim of minimum runtime.

**Generic log-concavity is false even in the true normalized concentration ticket.** For binary B=(1/2,1/2) and counts (2,2), L(alpha)=alpha(alpha+2)/[16(alpha+1)(alpha+3)]. At lambda=alpha/(1+alpha), L(lambda)=lambda(2-lambda)/[16(3-2lambda)]; d²logL/dlambda² at lambda=1 is +2, and the exact neighboring ticket-score inequality demonstrates failure of concavity. This particular curve is monotone; it is a counterexample to a concavity-based generic search guarantee, not evidence of multiple competing maxima. Hence finite search is the safe reference; stronger structural certificates if proven may accelerate it.

## 2. A genuine cross-state prior without false pooled counts

Use finite positive B0, beta>0,

    theta0 ~ Dirichlet(beta B0),
    theta_q | theta0 ~ Dirichlet(alpha theta0), independently for every state.

For finite positive alpha, conditional integration of local theta gives the state-count factors as above with B_q=theta0. Correct next predictive law is

    P(y | q,h) = (C_qy + alpha E[theta0(y)|h])/(N_q+alpha),

where the expectation uses the **true posterior** of theta0 and the observed state occupancy counts, not raw global pooling. The distinction matters even in the smallest example: uniform binary beta=2, alpha=1. Two observations of y in the same state give L=5/12 and posterior mean for y=7/10. One observation of y in each of two states gives L=1/3 and posterior mean 3/4. Pooled raw counts are identical, so they cannot be sufficient for this hierarchy. A dynamically pooled base is still a proper causal law if constructed from earlier observations; it is not automatically this exact posterior.

### Exact positive polynomial and mandatory table factoring

Write each symbol-specific polynomial

    f_y(z) = product_q (z)_{C_qy} = sum_m s_{ym} z^m.

All s are nonnegative integers, and the powers count summed local latent tables. Let m_y be number of occupied state-symbol cells for y, M0=sum_y m_y, N=sum C, R=N-M0. Extract mandatory z^{m_y} from each polynomial; store only R_y=N_y-m_y residual coefficients. No likelihood truncation.

Let (beta B0y)_m be rising factorials. Define shifted

    G_y(u) = sum_{r=0}^{R_y} s_{y,m_y+r} (beta B0y)_{m_y+r} u^r,
    H(u) = product_y G_y(u) = sum_{r=0}^R H_r u^r.

Dirichlet moments give **one alpha-independent coefficient bank** once per beta:

    E_r = H_r / (beta)_{M0+r},
    L(alpha) = alpha^{M0-M} (sum_r E_r alpha^r)
               / product_{q:N_q>0}(alpha+1)_{N_q-1}      (alpha>0),

where M is number of nonempty states. This exactly sums all latent table assignments; the state and symbol correlations remain via the total number of tables in the beta denominator. M0-M nonnegative. Shared mandatory alpha factors cancel before evaluation. The root polynomial degree is **R=N−number of occupied state-symbol cells**, not N. In the 200 singleton-state control R=0, hence one coefficient, and every alpha (including endpoints) agrees with the global prior predictive. In general, repeated-symbol within-state evidence grows R and retains the uncertainty that pooling discards.

Alpha=infinity makes all states share theta0; L is the last coefficient and next distribution is the global Dirichlet predictive. Alpha=0 makes each visited state homogeneous; if M0>M the path has zero probability. Otherwise L=E0/product_{nonempty q}(N_q-1)! and posterior theta0 is Dirichlet(beta B0 plus counts of which value each nonempty state first acquired). This is *not* base-only; flat alpha=infinity differs from hierarchical alpha=infinity.

### All posterior means in one reverse pass

Set z=sum E_r alpha^r after cancelling the common alpha^{M0} numerator. Define u_r=alpha^r/(beta)_{M0+r+1}, T=sum H_r u_r. Reverse the polynomial product tree. At node H=A*D with adjoint v_j, send to A the vector sum_j D_j v_{i+j}, and to D sum_i A_i v_{i+j}. At symbol leaf y let a_{y,r} be its adjoint, Y_y=sum_r r G_{y,r} a_{y,r}. Then

    E[theta0(y)|h] = ((beta B0y + m_y) T + Y_y)/z.

Proof: integrate the extra moment theta0(y) in each monomial. Its numerator adds one to the rising-factorial exponent in y and to the total-beta denominator; linearity leaves the common beta B0y+m_y and residual table exponent r. Reverse convolution computes exactly that residual expectation for all symbols. No independent exponential re-enumeration per symbol. Coefficients and rational arithmetic remain positive. Implemented exact.

Cost: naive integer polynomial multiplication by linear factors over residual degree R and tree products/reverse convolution use O(R²+R log K+K) coefficient operations for K symbols, in addition to scans of supplied state rows, their K-symbol counts, and O(N+K) rising-factorial operations for beta factors. The balanced convolution tree can store O(K+(R+1)log K) coefficient entries, worst up to this many rational objects; Python object/branch overhead and arbitrary integer limb lengths must be charged. Horner alpha evaluation length R+1, with required denominator rising factors O(N) in this reference (can group repeated N). Per-prediction production implementation would need incremental product-tree updates and/or certified interval bounds; this reference recompiles on a changed count snapshot and does not claim language-scale speed. Even if R=0 there is a nonzero cost of reading the counts and large beta moments. Every beta candidate needs its own weighted polynomial, while integer symbol coefficients are beta-independent conceptually; the reference rebuilds those as well and charges it. Code and work can be larger than flat memory; finite mode selector retains base-only.

## 3. Hyperparameter uncertainty without duplicated memories

Let (w_a=P(α=a|h)) be current posterior over a finite menu, common fixed B and same local state counts. For N>0, write

    v(N) = sum_{a finite} w_a/(a+N)  (infinity contributes 0).
    p(y) = [1-Nv(N)] B(y) + v(N) C_y.
    alpha_eff(N) = 1/v(N) - N if v>0; else infinity.

Identity follows by summing the normalized component predictors. N=0 all models predict B. A single common count state plus the scalar menu posterior yields the **exact mixture read**; no separate count states per alpha. The posterior still updates each component's likelihood after observing y, so update cost is not magically O(1). The effective alpha is nondecreasing in N *for a fixed posterior vector*: -v'/v²≥1 by Jensen or Cauchy-Schwarz (treat infinity as zero), hence alpha_eff'≥0. For finite menu devoid of infinity, it lies between min and max alpha; as N→infinity it tends to the posterior arithmetic mean. Positive mass w∞<1 yields alpha_eff/N→w∞/(1-w∞). The actual posterior changes over time; no general time-monotonicity claim. Different hierarchy bases conditional on a, latent change states, or different routing are not covered by this scalar collapse.

A declared prefix-code prior w_a=2^{-real code length_a}, with unused Kraft mass assigned to a stated proper fallback, produces integrated evidence sum w_a L_a. For each member, cumulative excess negative log2 loss ≤ -log2 initial w_a ≤ its code length; a pathwise inequality, independent of correctly guessing a world prior. This supplies a robust option to hard FIT model selection. It does **not** erase cost of shipping the menu, posterior storage, exact arithmetic, or evaluating all components, nor imply that code lengths are neutral if chosen after the same data. A fixed prior code/deployed menu is needed for the regret statement. No artificial posterior probabilities or Bayesian performance claim outside this model.

## 4. Changepoints: true reset Bayesian evidence, not a tuned forgetting number

An alternative when a static categorical law fails is a latent segment start S. On the next observation q_t chosen using past only, choose a reset *before* y_t with probability h g(S,t,hist), 0≤g≤1, shared finite h ticket in [0,1]. g may depend on observed earlier histories and the latent start, but not current/future outcome or unobserved other latent states in the independent-local case. For no reset use exact Dirichlet predictive from occurrences of q_t in the run; for reset use B_q. Update latent start weights by multiplying respective realized emissions, merge all resets into start t, sum terminal weights. At fixed actual prefix (before next y), posterior normalized weights give a proper mixture of normalized predictive distributions and sum to one. New symbol updates only after scoring.

Global reset erases all state counts together and maintains one joint run boundary. Independent state-local visit resets have one run per q: if hazards are functions of own latent history plus observed earlier histories and no cross-hidden dependence, the sum over latent paths factors by q for the fixed full observed path even with adaptive observed routing. Do **not** multiply independent filters for a global shared reset, hierarchical common theta0, or hazards coupled through each other's latent states; those require a joint positive graph.

Fixed alpha and route: continuation factors depend only on actual earlier observations in the candidate latent run. Reset hg and nonreset 1-hg=(1-h)+h(1-g) are positive homogeneous polynomials in h and 1-h. Forward/run DP with multiplication, addition and exact degree alignment produces one polynomial for all h values; distinct local state polys multiply for shared h. All path probabilities and ordered likelihood are exact, including censoring at the observed endpoint (no fictitious final reset). For each alpha, the implementation chooses scalar exact DP vs polynomial from structural coefficient-work count, with explicit force for differential checks. This choice is operation-count heuristic, not measured full runtime optimum/physical RAM proof; exact scalar path is always available. Alpha=infinity flat has identical base regardless reset, short-circuit; h0-only uses flat histogram. For n visits naive all-start continuation preparation and scalar recursion cost O(n²) rational number operations and O(n²) prepared emission table storage, O(n) live weights. Dense all-h polynomial reference has O(n³) coefficient operations/O(n²) live coefficients; actual integer costs can grow. Independent local streams reduce n²/n³ terms to sums of per-state lengths, plus exact multiplication of their polynomials. Work and raw/latent histories still charged. Alpha and hazard menus coupled by actual model price/feasibility. The code does not certify arbitrary adaptive hazard programs, global hierarchical resets, or open vocabulary where B support/integration changes.

## 5. Unified finite architecture menu and reproducibility

`choose_modes(records,B,flat_menu,hierarchy,reset_modes,wire_bits,allowed)` offers one proper comparison over the **same ordered causal record path** and supplied state sequence: base-only (flat α=∞), independent static states, true hierarchy with finite beta/alpha, and global or state-local reset. Each branch computes its exact maximum over feasible declared tickets with the real caller's wire length, then picks the greatest exact priced likelihood. Models with no feasible candidates are skipped. This is an exact finite architecture-mode choice, not a theorem that all possible state representations/operations, infinite parameter sets, or codec schemas are optimized. Wire prices/predicate supplied by caller; the demo uses small artificial integer prices strictly to test correctness. Model-specific state counts or changing B_t outside these semantics have to be recomputed, not scored on an incompatible frozen route.

Files:
* `bayes_conc.py` — `pretrain_bayes_concentration_source.py`: exact flat/causal factor banks, ticket selection, true hierarchy, posterior effective concentration and code-prior model update.
* `bayes_reset.py` — `pretrain_bayes_concentration_reset.py`: exact scalar/poly/global/local reset evidence, next predictive and mode selector.
* `bayes_test.py` — `pretrain_bayes_concentration_test.py`: deterministic finite independent controls.
* Dependencies `mixture_power.py` from `pretrain_program_mixture_power.py`, `renew_poly.py` from `pretrain_renewal_tied_edits_poly.py`, and the project's preexisting `qrnn.py` exact directionally bounded log comparison with integer fallback (`pretrain_experiments_quant_recurrent_20261231.py`).
* Run `PYTHONDONTWRITEBYTECODE=1 python3 bayes_test.py` with modules and dependencies available. No external datasets or model training needed.

Exact controls (check.json): 400 independent latent table sums and posterior means, 3460 next-symbol evidence ratios, 100 endpoint checks, 200 singletons degree-zero collapse, pooled-count nonidentifiability witness; 1190 final-histogram/sparse-factor/causal-path comparisons, 70 exact priced alpha winners; exact true-ticket nonconcavity; 7 sequential hyperparameter mixtures and code-regret comparisons, monotonic fixed-weight effective concentration; 520 all-hazard direct path evaluations, 512 independent-local factor evaluations after excluding impossible posterior histories, 256 next-symbol reset evidence ratios; one 60-feasible candidate global mode selection checked against full list. These are mathematical/differential controls, **not** predictive benchmark improvements, practical state-space architecture quality, or GPU results. No source data reused, no paid resource.

Deployment decision: the one-state sufficient statistic for flat concentration is the appropriate immediate competitor to a learned fixed interpolation when causal routing is fixed. Genuine hierarchical borrowing is identified by repeated same-state vs cross-state evidence and residual table complexity; if causal pooled priors or constant base attain comparable proper out-of-sample likelihood at lower full price, do not deploy this expensive exact hierarchy. For sparse programs with modest R, the exact bank is useful to constrain data-driven hyperparameter choices; for long repeated-state streams or correlated global resets, first bound coefficient/limb/hidden-state work and then select admissible exact or explicitly approximate alternatives. The present implementation preserves the exact reference/fallback. No further special variants absent a real deployment need.