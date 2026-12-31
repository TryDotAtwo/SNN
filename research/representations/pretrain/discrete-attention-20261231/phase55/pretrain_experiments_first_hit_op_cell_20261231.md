# First-hit compiler for exact tied deterministic native op-cell learning

## Scope

Prior stable residual uses proper native transitions p_{t+1}=γ F_{x_t}#p_t+(1−γ)k_{x_t}; exact neutral Jensen lower L=Σ p_t·ℓ_t. Reset library block is linear for fixed operations and all-use O(NK). Here jointly move **one shared deterministic map cell** at all its occurrences, every possible destination, with arbitrary noncommutative other operations and repeated tied hits. Source-only theorem/implementation (no actual raw or synthetic model fit), solves coordinate of conservative neutral certificate with actual RLS1 wire, not full marginal likelihood optimizer. Parent approved, no overlap with full signed SHN1 scorer or training mutation batch. Generic first-hit/adjoint ideas classical; exact concrete compiler and measured same-objective savings are the result.

## 1. Exact all-use first-hit decomposition

Fix K states, actual observed raw sequence per document and proper initial/reset rows, γ∈[0,1]. One tied cell for every byte x in declared group G, state z0, changes destination to candidate j∈{0,..,K−1}. All incumbent cells in group have same old destination, all other deterministic maps fixed. Actual local contribution ℓ_t(z) known signed rational lower (Taylor or log interval from prior). Neutral retained-path adjoint for candidate j:

    V_t^j(z)=ℓ_t(z)+γ V_{t+1}^j(F_{x_t}^j(z)), V_N=0.

By prior telescope, full neutral functional

    L^j=π V_0^j +Σ_t (1−γ) k_{x_t} V_{t+1}^j

per doc. No commuting/LTI/stationarity assumption.

Censor first use of variable edge: for any time/state (t,z), follow fixed deterministic maps until first later or current hit (x_τ in G,z_τ=z0) or document end. Exact affine summary

    V_t^j(z) = A_t(z) + D_t(z) R_τ^j,

where R_τ^j=V_τ^j(z0), D_t=γ^(τ−t) for first hit, else0. Both A,D,hit ID independent of candidate destination. Backward:
- terminal A=0,D=0,no hit.
- if current (t,z) actual hit, A=0,D=1,hit=t (R includes contribution at current hit).
- otherwise successor s=F_x(z) fixed; A_t=ℓ_t(z)+γ A_{t+1}(s), D_t=γ D_{t+1}(s), inherit hit ID.

At each potential hit raw time τ (x_τ∈G), store all K candidate successor summaries at τ+1 and ℓ_τ(z0). Then for destination j,

    R_τ^j = ℓ_τ(z0)+γ[A_{τ+1}(j)+D_{τ+1}(j) R_{hit(τ+1,j)}^j].

Referenced hit strictly later; finite reverse chronological DAG. No expansion of multiple hidden paths or polynomial powers of repeated shared variable. All occurrences of same edit used as j, including arbitrary repeated revisits. Deterministic path required; for general stochastic F single first-hit affine summary can branch, no same O(NK) claim.

Aggregate all initial/reset uses **during backward prep**, before current byte updates, using current V_{t+1} summary and weight (1−γ)k_x, and initial π at doc start. For each source term weight w(z), add w A to common scalar C0 and w D to common hit coefficient W_τ. Thus

    L^j = C0 +Σ_τ W_τ R_τ^j.

Exact every candidate j. Only keep working K summary vectors plus K successor summaries per potential hit time, common W and C0. Time O(NK) backward prep + O(Hits·K) all destination values/weighted sums, versus K whole neutral replays of O(NK) each. Memory O(Hits·K+K), unlike direct streaming one candidate O(K); explicit resource tradeoff. Code supports logical hit-record cap counted before compilation; direct exact replay fallback preserves semantics, or explicit unresolved if not admitted. Logical triples not hard physical bytes/RSS. No arbitrary short history truncation. γ=0 operation effect absent (scores same, code may change), no-hit same; γ=1 no reset but exact initial path.

## 2. Bounded fixed-point first-hit compiler and actual error

Exact rational A,D,R widths can grow with horizon. For Dgrid≥1 use nearest integer ticks for A, discount and R independently, all computations given rational ℓ and γ. Discount always in [0,1]. At nonhit update A tick =round(Dgrid·ℓ+γ A_next_tick), discount_tick=round(γ discount_next_tick). At hit summary A0 and discount exactly Dgrid. For candidate R tick=round(Dgrid·ℓ_hit+γ[A_next_tick+discount_tick·R_next_tick/Dgrid]). Aggregate exact weights multiplied by decoded ticks; score algebra exact for these approximations.

For 0≤γ<1 let δ=1/(2Dgrid), B=max|ℓ|/(1−γ) actual uniform bound on exact V/R. A and discount error each ≤E=δ/(1−γ). Along later-hit recurrence, product error bound |Dhat Rhat−D R|≤E B+err_R because Dhat≤1. Thus uniform

    err_R ≤ [δ+γ E+γ E B]/(1−γ),
    err_V ≤ E + E B + err_R.

All candidate total reward score error ≤ (#nonempty_docs+(1−γ)N) err_V; source weights nonnegative and total this amount (slightly conservative includes last zero future). This is uniform over all K destinations, not only incumbent. γ=1 discount1 exact; along each deterministic retained path, A segment and hit-R rounds count at most one per time, so total absolute error ≤Nδ across docs (reset weight0), no false contraction. Choose smallest power-of-two Dgrid such that this bound≤requested actual absolute certificate tolerance (linear in1/Dgrid), e.g. from desired paid sign gap. No horizon magic. If too costly or intervals overlap, exact rational compiler or direct admissible fallback.

Rounded state payload widths: A/R magnitude ticks bounded by Dgrid times B and rounding error, discount ticks≤Dgrid. Source aggregation weights use fixed checkpoint rational initial/reset and γ denominators; with common denominator L of these fixed source weights, C0,W denominators divide Dgrid·L, final summed R terms divide Dgrid²·L, numerators grow with count/range, not γ^N. Actual Python overhead, rational lcm and integer counts still charged; no universal fixed low-bit end-to-end memory. Exact source widths may grow with horizon.

## 3. Actual code and coordinate decision

For each offered destination construct actual edited shared map tuple and canonical RLS1 wire, including dictionary merges/splits with reset pairs, all framing. Subject real module wire room, optimize L^j−(28/5)·bytes (previous rational conservative upper fee). Exact route yields exact best coordinate and canonical shortest/lex tie. Rounded route compares candidate lower/upper; if unique strict separated best, certified; otherwise unresolved best, can still certify strict improvement relative incumbent if its lower > incumbent upper. Optional exact fallback on ambiguity charges prior bounded prep. Off comparator optional (birth) not mandatory inplace coordinate. Positive absolute certificate implies paid actual improvement over neutral base by Jensen; increasing neutral certificate does not alone guarantee actual marginal NLL improves relative another nonneutral model. Full exact/interval marginal acceptance required before real training. Multiple simultaneous cell edits or arbitrary stochastic transitions not solved by same deterministic single-hit complexity.

## 4. Source-only controls and measured full candidate scoring

Restore first_hit_op_cell.py with stable_residual.py and neutral_reset_library.py dependencies. CPU process2.701624s, peak19,316 KiB, no actual raw source or fit. Arbitrary signed local rewards verify the exact functional, not reasoning quality.

- 40 arbitrary noncommuting operation/source sequences,160 all-destination scores vs direct exact neutral replay,676 potential hits, bounded fixed-point intervals each; actual CP coordinate optimum/tie exact. Four direct fallback and four explicit cap refusals; no-hit/γ0 scopes. Gamma1 included in arbitrary controls.
- One same-objective execution comparison (not training): N512,K16,A8,70 potential hit raw times and16 tied destination candidates. Direct all neutral replays1.423575s. Exact compiler prep.144361 + all queries.029536s, common actual CP pack all candidates.045648s. Full same-scope including code ratio (1.423575+.045648)/(.144361+.029536+.045648)=6.69213× CPU, no extrapolation to actual raw marginal likelihood/large GPU.
- Actual prep updates8,192, source terms8,208, candidate hit updates1,120, stored logical hit-successor triples1,120 (not full N×K summaries). Exact A max numerator/den width387 bits, discount385 bits (these fields, not whole score/RSS).
- Derived requested absolute error≤.01 nat: Dgrid1,048,576, uniform bound45537/6815744≈.00668nat; observed max candidate error.000240854 nat. Rounded prep.173014s, queries.020345s; A ticks22 bits, discount21 bits. Rounded small control not faster than exact, but bounded widths avoid growth; no runtime claim beyond measurement.

Substantive result: exact tied deterministic **operation cells**, not only reset rows, learnable as one all-use block without replay per destination. General arbitrary noncommuting retained transitions, actual code and honest approximate/resource fallback. Real joint residual training still blocked by strong base unavailable; no quality/answer gain claim. Parent next independent task SHN1 signed affine GPU hot-path design only, no toy paid GPU.
