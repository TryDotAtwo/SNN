# Horizon-independent finite-bit signed predictive state under a whole stopped raw-law TV contract

31 December 2026. Builds on verified general signed Lorentz cone SCN1/SCN2 model. No new data, fit, GPU or expensive sequence repetition. This approximation theorem is for total variation on the distribution of complete finite byte/token strings ending at STOP, not uniform accuracy of next-token conditional after every conceivable observed prefix. Explicit requested error contract, exact proper rounded model, no hidden exact shadow.

## 1. Intrinsic base norm and contractivity

In centered homogeneous row chart C={(m,z):m≥0,zᵀGz≤H m²}, H>0,G positive definite, ξ=e₀. Define base norm of any signed row v by
‖v‖_B = inf { xξ+yξ : v=x−y, x,y∈C }.
Its explicit form is
‖(m,z)‖_B = max( |m|, sqrt(zᵀGz/H) ).
Proof: any such decomposition has masses a,b≥0 with a−b=m and spatial difference norm≤sqrt(H)(a+b), lower bound follows. Conversely choose s equal to the max, a=(s+m)/2,b=(s−m)/2; when s>0 split spatial z proportionally as x_z=(a/s)z, y_z=−(b/s)z, each feasible. If s=0 take zero. For positive state v∈C, its base norm is exactly mass vξ; for mass-zero differences of normalized states it is metric spatial error divided by sqrt(H).

Certified model has T_b preserving C, and STOP τ∈C* with Σ_b T_bξ+τ=ξ. Therefore the full positive instrument is **contractive in this signed base norm**:
Σ_b ‖v T_b‖_B + |vτ| ≤ ‖v‖_B.
Indeed for the minimizing positive decomposition v=x−y, each output state T_b and STOP functional positive; use triangle inequality and sum the positive masses, exactly xξ+yξ. This is the correct unnormalized joint-output metric, not a claim that every normalized projective operator is Lipschitz≤1 on state vectors. Rare-symbol posterior normalization may arbitrarily amplify conditional differences.

## 2. Quantize normalized state, prove properness and whole-law error

Let Q map every normalized cone state (mass1) to a normalized grid state in C, with base-norm error at most δ. Rounded process uses exact current rounded-state probabilities p_b=xT_bξ, STOP xτ. On emitted b with p_b>0, set its next state to Q(xT_b/p_b). No clipping negative probabilities, local target masking, success renormalization or exact-shadow state. Child state before Q is in C by invariance.

Use any existing properness witness h with h−ξ∈C*, h−Sh−ξ∈C*, S=Σ T_b. Let
E = upper bound on sqrt(H h_zᵀG⁻¹ h_z),
Hmax=h₀+E ≥ sup_{normalized cone x} xh.
Only **mass-zero** rounding differences occur; hence their effect on h is ≤δE, not δHmax. For each normalized rounded state x, expected next positive-state potential over all emitting outcomes is at most
xh−1+δE·Σ_b p_b ≤ xh−(1−δE).
If δE<1, define V_n=Σ_{|w|=n} P_hat(prefix w) x_hat(w) h. Nonnegative V_{n+1}≤V_n−(1−δE)P_hat(L≥n), summing finite n then monotone limit proves
E_hat[L+1] ≤ Hmax/(1−δE),
so a.s. STOP and finite mean. This does not need a uniform STOP probability lower bound; it follows by drift even for general cone-positive projective dynamics. If old certificate is uniform STOP margin s>0, use h=ξ/s, E=0, Hmax=1/s; rounding does not affect potential. No assumption of independence of state and STOP.

Let exact unnormalized prefix row a_w=α T_w; rounded unnormalized row b_w=P_hat(prefix w) x_hat(w), zero row at impossible prefix. Then b_{wb}=b_w T_b + e_{wb}, where e has mass0 and ‖e_{wb}‖_B≤δ P_hat(prefix wb). STOP probability at prefix w is a_wτ and b_wτ. Applying full instrument contractivity and triangle inequality gives
|a_wτ−b_wτ| + Σ_b‖a_{wb}−b_{wb}‖_B
≤ ‖a_w−b_w‖_B + δ Σ_b P_hat(prefix wb).
Sum over all finite prefixes of fixed depth, telescope previous frontier norm against next frontier norm. Initial norm discrepancy δ₀=‖α−Q(α)‖_B. At depth n the accumulated STOP L1 difference through n plus nonnegative remaining frontier norm is ≤ δ₀ + δ Σ_{k=1}^{n+1} P_hat(L≥k). Both processes proper; monotone limit gives rigorous full finite-string law bound
2 TV(P,P_hat) ≤ δ₀ + δ E_hat[L] ≤ δ₀ + δ (Hmax/(1−δE)−1).
No conditional-state Lipschitz factor, no maximum output horizon required. It is a bound on joint raw output distribution including STOP.

For explicit requested whole-law tolerance 0<ε<1, conservative δ₀≤δ gives safe choice
δ = min(1, 2ε/(Hmax+2ε E)).
It satisfies δE<1 and exact bound ≤ε. Use a certified rational upper E (exact rational square root if available, otherwise least power of two above sqrt, no guessed epsilon/threshold). If initial spatial coordinates are dyadic and chosen grid is fine enough to represent them exactly, δ₀=0. From
δ(Hmax−1+δE)/(1−δE) ≤ 2ε,
a stronger simple rational sufficient value is
δ_exact = min(1, 2ε/(Hmax−1+(1+2ε)E)),
with denominator zero treated as δ=1 (bound says no emitted steps). Uses δ²≤δ, no fit; when E=0 and Hmax>1 this is exact step-budget inequality. Build both analytic profiles, compare actual payload bytes and named signed bits, tie stronger TV; no optimality over all possible quantizers asserted. For non-dyadic initial only generic route needed. Exact ε=0 uses previous exact model, not an alleged finite grid guarantee.

## 3. Constructive cone-valid dyadic quantizer and physical code

Given δ∈(0,1], set Gsum=Σ_ij |G_ij|. Choose dyadic spacing q=2^(-p) with minimal integer p satisfying q² Gsum≤δ² H (respect extra p_min for exact initial if offered). Componentwise nearest grid rounding of any vector has metric error ≤q sqrt(Gsum)/2≤δ sqrt(H)/2. First try nearest rounding of original normalized spatial z. If still in declared ellipsoid, accept, actual error≤δ/2. If outside, shrink inward once to (1−δ/2)z then round. Triangle inequality ensures radius≤(1−δ/2)sqrt(H)+δsqrt(H)/2≤sqrt(H), total base error≤δ. Exact rational quadratic checks verify cone validity and error; integer nearest with deterministic ties. This is not clipping in model space. Initial exactly representable state remains unchanged by nearest first.

Coordinate bounds |z_i|≤sqrt(H (G⁻¹)_ii) imply signed grid integer range ±M_i, M_i=floor(sqrt(H (G⁻¹)_ii/q²)) exactly via integer sqrt. Store fixed-width code of offset by M_i, or mixed radix if its **whole-byte** payload is strictly smaller; tie bit lanes avoids unnecessary divisions. Unused codes and outside-cone restore rejected. Actual state physically stored as one fixed byte payload (not a list of full rational coordinates); reconstruct integer homogeneous x=(den(q), q_num m_i) only transiently. For fixed certified model/metric/potential, p=O(log(1/ε)), state payload O((d−1) log(1/ε)) bits **independent of time horizon**, with model-dependent constants; no absolute constant-width guarantee if model parameters/resources change. Exact coefficient/weight code may still be variable-width, no claim all weights low-bit.

For T_b=c_b A_b with primitive signed integer A_b and rational scale, each read P(b)=c_b (xA_b)_0/x₀; compute exact integer y=xA_b, normalize its spatial fractions by y₀ then quantize, discard y. No gcd-accumulating hidden exact state, no retained raw history. Completed integer matvec absolute component bounded by Σ_i |A_ij| X_i with X₀=den(q), X_i=M_i num(q), so all per-step temporary integer payloads and rational rounding bounds are dimension/coeff/grid dependent, not growth with T. Actual exact fraction arithmetic and Python metadata/scratch charged separately, named integer completed matvec width bound is not total allocator/RSS. Reader can sample exact categorical tickets from current rounded law given unbiased randbelow ABI. Portable SGQ1 wrapper includes fully verified SCN1/SCN2 model/cert and explicit rational TV target; loader derives same grid analytically. Dynamic state payload separate from checkpoint. Optional exact fallback for an arbitrary requested prefix must replay original raw prefix or retain exact shadow and charge it; no free reconstruction from rounded state.

Important distinction: long-horizon exact fully conditional prediction of previous signed rank3 rotation required growing precision; this finite-state approximation controls **whole stopped law**, and need not approximate next-token law after exponentially rare long prefix. For any prefix cylinder A with masses p=P(A), q=P_hat(A)>0 (and p>0), total conditional TV ≤ε/max(p,q) by L1 decomposition over A and Aᶜ. It can be vacuous for rare prefixes. Hence general per-prefix NLL/argmax/quality guarantee does not follow from stopped-law TV. Infinite no-STOP streams or infinite expected output are outside this theorem. If user requires per-step accuracy under adversarial observed prefixes, use separately certified horizon/conditional control or exact fallback with full history cost.

## 4. Actual existing root CP analytical price, no long-sequence rerun

Previously verified general SCN1 99B SHA336935bc944a12f7fe2ffdd513c57aa37f639c1b829fda784a0f1b542588df70 from root 70B SHN1 exact learned signed population model; G=I₂,H=1/256, center moved to0, α=(1,1/16,0), STOP exactly1/4. No new raw data or refit. Same earlier error magnitude 1/100, **new explicitly whole complete STOP-law contract**, not identical conditional-horizon contract.

Proper h=(4,0,0), Hmax=4, mass-zero sensitivity E=0, drift1 and expected steps≤4 (emitted≤3). Initial dyadic exact.
- Generic profile δ=1/200, p=13, q=1/8192, indices±512, 11+11=22 named bits (3B), actual initial error0, TV upper3/400.
- Stronger exact-initial profile δ=1/150, p=12, q=1/4096, indices±256, 10+10=**20 named bits**, fixed3B resident payload (mixed radix19 bits but still3B, so bit lanes simpler), initial error0, certified total stopped-law TV≤1/100. Auto selects smaller named width at same whole bytes, no horizon, no empirical tuning. All-grid completed integer matvec named upper40 bits for actual primitives; all other fixed arithmetic/scratch separately. SGQ1 full checkpoint106B SHA6a4f34b8c569d24593c6f47e904cad9818270e231b47e9a40e3fd2894be05867 (includes general source99B + explicit contract), loader roundtrip exact. Specialized SHN1 source70B remains smaller code; no speedup or matched per-prefix claim.
- Minimal one actual first rotation correctness check: deterministic nearest original spatial point is indeed outside ellipsoid, inward shrink fallback triggered, exact normalized base squared quantization error1/65536 < (1/150)², exact first probability1/4, post-state packed hex993107, actual completed integer matvec36 named bits, state restore and rounded probabilities exact. Whole preparation/check .00785 s, no raw sequence or repeated1000-step test.
- Prior exact reader measured6901 named homogeneous state bits on old 1000-prefix history vs constant20 now, **different accuracy contract**, not comparable exact/conditional quality improvement. No natural-language long reasoning evidence. Entire raw STOP law error theorem, not empirical estimates.

Artifacts pretrain_native_signed_grid_20261231.py, pretrain_native_signed_grid_test_20261231.py, pretrain_native_signed_grid_test_result_20261231.json, this report. Source dependencies prior pretrain_native_signed_cone modules and relative W varints. Result preserves actual portable SGQ1 hex. No new source data/paid runs/Git writes.
