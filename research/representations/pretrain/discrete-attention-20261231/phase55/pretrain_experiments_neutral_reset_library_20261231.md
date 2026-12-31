# All-use neutral residual reset library: noncommutative adjoint and exact physical code optimizer

## Decision and scope

The stable residual source-only stage introduced proper positive tilt over a strong causal base, preserving base at neutrality and allowing a cheap Jensen paid-birth certificate. Its proposed initial binary/ternary state was a restricted signal offer only. Root approved general K and noncommutative input operations, **not another raw or synthetic fit**. Strong CGM baseline unavailable, so no real data. This stage learns/optimizes reset rows and their actual shared operation dictionary **for fixed proper operation maps, tilt rows and retention**, not full joint architecture or actual marginal NLL optimum. Mathematically exact all-use marginal removes full hidden replay for every candidate reset assignment. Full actual code objective uses previous conservative fee .7 nats/bit, so a positive certificate proves paid improvement; negative cannot exclude actual marginal gain.

Related classical adjoint dynamic programming and Jensen/EM are known; no claim priority on elementary telescoping. Substantive combination here: any noncommuting shared causal op maps, exact discounted adjoint of every reset use at once, uniform fixed-point certificate across all choices, exact dictionary + actual canonical dense/sparse routing code optimizer.

## 1. General neutral adjoint, no commute or finite-memory assumption

Let fixed positive base row B_b and positive tilt E_{b,z}=B_b a_z/Z_{b,z}. Neutral latent transition after raw symbol x:

    p_{t+1} = γ_t p_t F_t + (1−γ_t) k_{g_t},

where F_t is fixed proper stochastic kernel (deterministic shared operation in actual RLS1), reset row chosen by causal group g_t (raw observed byte in code), γ_t fixed. All values allowed to vary with causal observed prefix. Let ℓ_t(z) be any known lower contribution to expected log emission likelihood ratio in state z. For fixed actual tilt, neutral Jensen lower L=Σ_t p_t·ℓ_t, across doc resets. We can use previous rational Taylor lower for small relative tilt or arbitrary positive exact log enclosure, below.

Backward recursion V_N=0:

    V_t(z) = ℓ_t(z)+γ_t Σ_j F_t(z,j)V_{t+1}(j).

Then exact telescoping:

    p_t·ℓ_t = p_t V_t − γ_t p_t F_t V_{t+1}
             = p_t V_t − p_{t+1} V_{t+1}
               +(1−γ_t) k_{g_t} V_{t+1}.

Sum over t, with final term zero. Thus

    L = Σ_docs π V_0 + Σ_g k_g H_g,
    H_g = Σ_{t:g_t=g} (1−γ_t) V_{t+1}.

For common learned initial π, aggregate I=Σ_docs V_0. All coefficients are **independent of every reset row and initial choice**. Every tied use counted exactly once, arbitrary chronology/noncommutativity respected. For deterministic F_x gather Vnext[F_x(z)], O(N K) after contribution prep; dense stochastic F O(N K²), sparse/factorized cost actual. Per candidate reset library/initial score then O(A K), no full replay. This is exact linear functional, not a gradient approximation, for arbitrary fixed neutral operations.

If no code/other constraints, maximize each reset row over simplex by a deterministic basis vector at maximal H coefficient, initial similarly. Actual code can favor shared/fractional rows and routing indices; do not assume deterministic sufficient for arbitrary physical encoding. Implement finite offered menu including basis and any soft/existing rows, actual full code. Changing tied F_x itself changes backward coefficients and neutral paths; no false reset linearity for operation edits. General joint F/tilt architecture remains open; one block with real computational advantage.

## 2. Arbitrary positive tilt and uniform fixed-width coefficient error

For small relative positive gauge previous Taylor lower ℓ per (base state,byte,latent state) exact rational. More generally use exact log intervals on r=a_z(x)/Z_z>0. Range reduce r=m2^e, m∈[1,2), compute log m and log2 via atanh:

    log m = 2 Σ_{j≥0} u^(2j+1)/(2j+1), u=(m−1)/(m+1)∈[0,1/3].

After k terms tail ≤2u^(2k+1)/[(2k+1)(1−u²)]. Refine to actual requested per-event error ε (total Jensen tolerance τ split τ/N), include sign-aware e log2 bounds. Compute/cache lower ℓ for each used base/byte/state. Since Σ_z p_t=1, total difference from true **neutral Jensen expected log** ≤τ uniformly across all reset/initial candidates. This is not bound on full marginal likelihood minus Jensen gap. Positive lower still valid via Jensen. Source rational log series arithmetic has input/precision-dependent widths, not free.

Exact backward V with rational γ can grow widths; for γ<1 fixed D grid round each V component nearest (ties deterministic). Sup norm error e_t≤γ e_{t+1}+1/(2D), so ≤1/[2D(1−γ)] uniformly. Aggregate reset coefficient error at each event ≤(1−γ)e_{t+1}≤1/(2D), initial each nonempty document ≤1/[2D(1−γ)]. For any proper initial/reset rows, uniform linear objective error

    E ≤ N/(2D)+#nonempty_docs/[2D(1−γ)].

At γ=1 no reset influence, H=0; finite cumulative initial error≤N/(2D). γ=0 fine. Store V integer ticks, aggregate integer H and I first, divide by D and multiply (1−γ) once; no exact hidden shadow. Coefficient accumulators grow only with contribution range and count, actual bit widths charged; fixed state ticks not fixed whole memory. If approximate coefficients optimized exactly, chosen true lower obj≥measured best−E, true optimum≤measured upper+E; complete measured optimum yields at most2E true lower-objective regret. If log interval used, add τ to upper of actual neutral Jensen expected log. No such upper on actual marginal NLL. Choose D from desired uniform objective gap/actual code margin, not arbitrary state precision. Exact rational backward fallback available.

## 3. Exact paid dictionary and routing-code optimization

Fix K,A,γ,tilt and required deterministic F_x for each raw byte x; all native operation meanings fixed while reset library changes. RLS1 actual record is encoded reset row + operation map, dictionary deduplicated/sorted raw record bytes, byte→record index lookup shortest dense or default sparse, all frames actual varuint sizes, initial and tilt rows canonical. Offered finite proper reset row set and initial row set; caller can include incumbent. Model off (wire0, margin0) always available. Objective maximize rational lower L−(28/5)·actual_bytes under actual total residual room. Fee is strict upper ln2·8 bytes from previous proof. Exact optimum of this certificate, not actual likelihood or all possible row vectors.

Dictionary universe U = (reset row, required F signature) for each distinct required F_x and offered row. Enumerate candidate subsets D of records; require at least one matching F record available for every input symbol. Record order fixed by actual encoded bytes, determines actual varuint index lengths. Branch bound over included records and unprocessed possible candidates: optimistic linear score each byte max over still possible allowed records, initial max, deduct minimum actual mandatory record atoms (included and cheapest one per uncovered F), dictionary count header, shortest initial atom and ≥3-byte lookup atom. This bounds candidates whose **true used record set** lies in branch; noncanonical encoded subsets with unused records are not needed for completeness. Hard code cap same lower. Strict objective upper below incumbent prunes, equality retained for canonical tie. Explicit node/DP-work caps, unfinished upper maximum pending plus interrupted dictionary bound, not a fabricated optimum.

For fixed D, solve all lookup representations:
- dense raw payload: each chosen allowed record j contributes varuint bytes len(idx), additive gain H_x·k_j. DP over total payload bytes.
- default sparse: choose default j0; default allowed contributes zero override; otherwise pair varuint(x), varuint(j). DP state (override count, payload bytes), actual count/index/default header and outer atom byte size at end.
- Per symbol/delta cost retain max score (tie lex payload). DP for same state retains max gain and lex shortest **same-length encoded payload**, not numeric tuple order. Same override-count longer payload with no larger gain safely dominated; later options independent and code length strictly monotone in payload. Partial actual claimed length cap monotone. Initial candidate row score and atom length applied at final states, avoiding repeat assignment DP.
- After finishing represented lookup options, reconstruct actual model and canonical wire, score actual full code cap. Every offered assignment's canonical used dictionary and canonically chosen dense/sparse encoding is included in enumeration. DP may leave some represented D records unused; canonical repack removes them, renumbers indices downward (varuint sizes cannot increase), and chooses min lookup. If chosen sparse default unused, all entries are overrides and dense length no greater. Thus actual canonical bytes≤represented bytes. This cannot lose true optimum; any globally optimal actual assignment is considered in its own canonical D/mode, DP's no-worse represented objective produces actual no-worse objective. Pruning noncanonical supersets does not discard their canonical subset case.
- Tie objective first, shortest actual code, then lex actual CP. In canonical case of global tie, DP max score/lex payload cannot give better represented objective without beating optimum; if its canonical bytes shrink, actual objective would strictly improve (impossible at global optimum), so used set and length remain. Canonical mode lex min ensures returned CP no larger lex. Thus complete search yields exact objective and canonical shortest/lex tie over declared offered menu.
- Cap counts actual explored nodes, DP edges **and final pack evaluations**, upper calls separate; logical accounting not hard RSS. Dictionary universe can be exponentially large and DP states/payload memory grow, no polynomial global claim.

General code solver differs from earlier generic mixture-ticket branch: positive state transport **exact neutral reset functional** makes per-byte gain linear independent of other reset choices, but actual shared dictionary and front/default routing code nonadditivity is optimized rather than pretending every record cost separable.

## 4. Connection to SHN1 (no duplication)

Root signed affine Hankel realization may supply a causal base law B if independently certified proper and strictly positive on offered alphabet, or propose native operation structure. The adjoint identity algebraically holds for arbitrary fixed linear F, including signed, but Jensen and proper neutral state require actual nonnegative stochastic transitions. Do not plug signed affine transforms into latent probability update without positive representation/other proof. Current executable RLS1 deterministic proper op maps, no signed-cone or posterior split work. For SHN1 stopped raw law, STOP must be included as an actual outcome or separately preserved. This trace ABI scores declared document raw bytes; no claim arbitrary stopped residual remains a.s. finite merely from proper base. Uniform positive base STOP hazard and bounded tilt would preserve positive hazard, otherwise need separate termination proof. Root owns SHN1 raw reference; no old source/fit accessed.

## 5. Reproducible controls and full measured cost

Restore neutral_reset_library.py with stable_residual.py, stateful_renewal_inverse.py, unpaired_context.py and dependencies. Source-only CPU main6.348655s, additional format boundary .195456s, peak20,340 KiB. No natural text or synthetic model fitting. Signed sufficient-score fixtures verify mathematical optimizer, not learned language quality.

- 24 arbitrary noncommuting proper native/base sequences,120 all-use reset+initial candidates exact backward vs full neutral replay and uniform fixed-point interval. 24 arbitrary-positive log Jensen bounds,80 independent log interval controls.
- 32 exact finite code-optimization menus vs21,545 exhaustive actual reset/initial assignments, exact canonical optimum including ties in all;22 positive mathematical objectives (not quality evidence). Aggregate1,048 dictionary nodes,670 pruned,177 dictionaries,572 lookup modes,1,598 DP edges,780 final pack trials; four capped upper/lower controls and one rounded objective optimum guarantee.
- Actual varuint boundary130 distinct fixed operation records,1845B CP,131 nodes,8,774 DP edges,131 modes,1 actual final pack; exact sole assignment recovered. γ=1 and empty doc control.
- One scoped execution comparison, same exact neutral signed linear objective, arbitrary noncommuting maps, N256,K4,A8,64 reset/initial candidates: direct all neutral replays .529290s, common backward prep .008051 + all dot queries .015322 =.023373s, measured ratio22.645×. Contribution prep given same, not measured overall training or full marginal likelihood, no GPU/large-data extrapolation.

Substantive gain: exact all-use reset optimization with noncommuting state operations and actual physical library code, constant-width coefficient certificate optional. No need repeat neutral full hidden replay per candidate or ignore shared code. Still no actual strong baseline available, no raw preflight, no claimed model-quality/answer improvement. Next task should use this when real residual support/strong baseline available or address different full-cost bottleneck, not synthetic family sweeps.
