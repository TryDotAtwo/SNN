# Cost of a correct answer under observational semantic ambiguity

Independent critic, 31 Dec 2026. This is a general decision criterion linking raw-law equivalence, learned grammar/hard-selector version spaces, and full useful-answer cost. No corpus or new model test. The basic unweighted search-game structure is classical, not claimed novel: Peter Damaschke, [Deterministic versus Randomized Adaptive Test Cover](https://www.cse.chalmers.se/~ptr/tcrandj.pdf), especially §2.2 Propositions 3–4 and the fractional-cover approximation discussion; published Theoretical Computer Science (2016). We adapt the fractional covering interpretation to weighted complete generation/verification costs and give the exact iid-reset criterion, an adaptive robust lower, and consequences for learned semantic models. Min-sum set cover and target-presence search are related, but here the desired output may itself solve several possible semantic worlds and the task is to obtain a verified correct answer, not identify the full hidden hypothesis.

## Contract and information boundary

Fix an actual query, a finite set H of possible semantic hypotheses (worlds) compatible with information available before answering, and a finite offered answer set A. In world θ∈H, the correct answer set A_θ⊆A is nonempty. Different θ may agree on some/all answers. The offered answer set includes every candidate generation algorithm/output allowed for this decision; a lower bound for a restricted menu is not a lower bound for arbitrary unseen answers. For the main theorem, producing and soundly checking candidate a costs known deterministic c_a>0, the same in every world, including the cost of the successful attempt. The only semantic feedback is exact success or rejection. Independent external probes are considered separately. Setup, memory, compilation, training and expected latency vs tail caps must be charged under their actual resource contracts, not hidden in a nominal per-token rate.

An exact observational-equivalence class is a set of worlds giving identical joint law for all allowed raw-only training transcripts (including any admitted adaptive raw-context policy). Then any learner using only those observations and independent randomness has the same action law in all these worlds: no amount of such observations can distinguish them. For a finite empirical version space of training-compatible models that do not all have identical population laws, the same robust decision applies conditional on current uncertainty and no further observation; it is not an eternal sample lower against a future informative experiment. A code prior is a declared assumption, not automatically the empirical distribution of true semantics.

## Theorem 1: exact minimax iid-reset verified answer cost

For an iid proposal distribution q over A, with known sound binary verifier and independent repeated attempts, expected cost in world θ is

  C_θ(q) = μ(q)/p_θ(q),   μ(q)=Σ_a c_a q_a,   p_θ(q)=Σ_{a∈A_θ} q_a.

This follows by conditioning on the first attempt, even though success and cost are correlated through a: E[C]=μ+(1−p)E[C]. World with p=0 has infinite cost. Define the weighted fractional cover

  F(H)=min_{w_a≥0} Σ_a c_a w_a
       subject to Σ_{a∈A_θ} w_a≥1 for every θ∈H.

Then exactly

  inf_q sup_θ C_θ(q) = F(H).

Proof. For q with p_min=min_θ p_θ>0, w=q/p_min is feasible, with objective exactly μ/p_min. Conversely feasible w gives q=w/(Σw) and p_θ≥1/(Σw), hence robust retry cost ≤Σ c w. Positive costs and finite nonempty covers attain the optimum. Thus exact equality and an executable iid policy. If no answer can cover a possible θ, F=infinity and no finite guaranteed answer cost in the menu. The LP dual is

  F(H)=max_{z_θ≥0} Σ_θ z_θ
       subject to Σ_{θ:a∈A_θ} z_θ≤c_a for every a.

Any feasible dual is an independent lower certificate. The dual distribution below is a mathematical adversary induced by constraints, not a prior asserted about the user or data.

General cost/outcome correlation: if a randomized attempt type a has per-world expected total attempt cost c_{θa} and success probability p_{θa}, with independent reset, robust threshold K is feasible iff there is q≥0,Σq=1, each Σ q p_{θa}>0, satisfying Σ q_a(c_{θa}−K p_{θa})≤0 for all θ. This is a linear feasibility test at fixed K, no independence between attempt cost/outcome assumed. It reduces to the weighted-cover identity only under the main common deterministic cost and deterministic success contract.

## Theorem 2: binary rejection feedback improves worst expected cost by at most factor 2

Allow arbitrary randomized sequential policies, which may remember rejected candidates and choose the next candidate adaptively. Before success, verifier reports only the same sound rejection symbol; no additional semantic information or world-dependent timing is returned. Deterministic common attempt costs as above. Let A*(H) be the minimum worst-world expected total cost to a verified correct answer.

  F(H)/2 ≤ A*(H) ≤ F(H).

The upper bound uses the optimal iid policy from Theorem 1 (rejection-aware skipping may improve it). For the lower bound take an optimal dual z, let ν_θ=z_θ/F(H), and fix all independent random choices and indistinguishable training observations of the policy. Before the first success, the policy follows one all-rejection sequence of candidate tests (it may stop unsuccessfully; that gives infinite cost-to-correct on the missed worlds). For any cost budget t, worlds succeeding by t must be covered by candidates completed along this sequence whose cumulative cost is ≤t. The dual bound and subadditivity of covered mass show

  Pr_{θ~ν}(verified success by cost t) ≤ min(1,t/F(H)).

Average over the policy seed; integrate the nonnegative cost survival probability:

  E_{θ~ν,policy} C ≥ ∫_0^{F(H)} (1−t/F(H)) dt = F(H)/2.

Worst-world expectation is at least this dual-weighted mean, proving the bound. This is the weighted analogue of classical target-presence fractional-cover lower bounds. It is asymptotically sharp: for m possible distinct singleton answers, each cost 1, F=m, uniform random permutation has expected cost (m+1)/2 for every θ. The average over a uniform world proves no strategy can do better (distinct candidates completed one by one). Thus iid opt/optimal sequential cost tends to 2, not an unbounded advantage from caching negative results. Unequal costs can give tighter bounds, no exact sequential optimum claimed generally.

For a deterministic hard guarantee on total cost (for every world, no probability of failure), the optimum over deterministic binary rejection policies is instead the minimum **integral** weighted set cover. All-failure path must eventually cover every possible world, and any cheapest covering list succeeds within its total cost. Randomized expected and deterministic hard-cap criteria differ; fractional cover is not a worst-path capacity guarantee.

## Semantic/architectural consequences

If each world has exactly one correct answer and there are m distinct possible answers, only those distinct answer classes matter; with common per-answer cost c, F=mc. No verifier, first-response worst success ≤1/m (uniform among possible correct answers attains it). With sound binary verifier, independent retries have exact minimax cost mc, and any randomized sequential policy costs at least mc/2. Thus a perfectly matched raw likelihood can still leave an exponential cost to a correct semantic answer, independently of representation/precision, if the same observational class permits exponentially many different answers.

For fixed learned state/grammar/query path and independent tied selector variables, each variable may have m_v distinct full emission vectors at its actual disjoint output positions. If all combinations are allowed/applicable, the answer image has exactly ∏_v m_v distinct strings (not the number of syntactic candidate assignments: quotient by actual emitted vectors first). If raw evidence leaves these as possible singleton-answer worlds, robust answer cost scales with this product under the same common per-candidate pricing and verifier contract, even though the code-weighted MAP can be computed cheaply by local factorization. If output lengths/positions interact, or multiple outputs semantically correct, use actual semantic image and cover incidence, not naive product or code count. This is the distinction between efficient MAP execution and guaranteed correct-answer acquisition. A fixed-architecture version space is not the full universe of raw-consistent models. An externally proved specification may collapse ambiguity, as in the all-legal-input PCFG certificate; raw finite training alone does not automatically imply that proof.

For a deterministic informative probe of complete cost d, yielding observable outcome o and partition H_o, the exact no-prior minimax iid-retry cost after the probe is d+max_o F(H_o), assuming no other resource change. Compare directly to F(H) to decide iid benefit. For unrestricted binary rejection search, a sufficient robust improvement is d+max_o F(H_o)<F(H)/2, since this upper after probe beats the no-probe lower. Otherwise bounds may overlap; this is unresolved, not proof that a probe is worthless. A known prior or per-world stochastic observation model permits expected-value optimization, but cannot be invented. Multiple probes, world-dependent costs, failure timeouts and reusable computation require their full joint model rather than the scalar shortcut.

This provides a mathematically grounded stopping/selection criterion: allocate additional learning or a semantic intervention only when it can shrink answer-cover ambiguity enough to justify its complete cost. Estimate/measure actual candidate costs or preserve intervals; low-bit faster candidates can reduce c_a but cannot remove an observationally indistinguishable semantic ambiguity without information/verified structural assumptions. For huge answer menus, feasible dual constraints give lower certificates and constructive candidate covers upper; column generation over actual grammar/output supports can be used, but no polynomial general claim, no free unseen outputs.

## Exact independent controls

Source `pretrain_critic_observation_cover_20261231.py` uses exact Fraction linear algebra, primal/dual vertex enumeration only for tiny constructed controls; no external LP precision or corpus. Executed in shared CPU cloud, output `{'exact_cover_primal_dual_controls': 56, 'all_permutation_dual_cost_checks': 6383}`, wall .5051s. For random tiny cover systems, exact primal=dual, normalized iid policy achieves exact F; every deterministic permutation's dual-weighted cost ≥F/2; minimum deterministic worst cost equals integral cover by exhaustive subset search. Overlap triangle F=3/2 and singleton m=1..7 sharp examples included. Exhaustive tiny verifier not an efficient general solver or empirical quality result.
