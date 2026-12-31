# Finite-bit signed reader with certified teacher whole-STOP-law KL

31 December 2026. Distinct stronger expected log-loss contract extending the previous base-norm complete-law TV result. No data, new fit, GPU or long-horizon repeat. Scope D(P||Q) where P is the exact declared proper signed native process and Q its rounded proper alternative. Expected NLL difference under the exact teacher's full stopped output distribution, not empirical language quality, not symmetric KL, and not arbitrary per-prefix logloss.

## 1. Weighted continuation norm for any proper cone-positive instrument

Use previous centered Lorentz-cone chart C, mass ξ, signed base norm ‖v‖_B=max(|m|,sqrt(zᵀGz/Hrad)). Proper exact model has nonnegative cone-positive T_b and STOP τ, Σ T_bξ+τ=ξ. Fixed potential h satisfies h−ξ∈C*, h−S h−ξ∈C* for S=Σ T_b. Let E be rational upper of sqrt(Hrad h_zᵀG⁻¹ h_z), Hmax=h₀+E upper normalized h, hmin=max(1,h₀−E)>0 lower normalized h. Thus hmin ξ≤_dual h≤_dual Hmax ξ.

For signed v introduce h-base norm ‖v‖_h=inf_{v=x−y,x,y∈C}(xh+yh). It equals vh on positive v and hmin‖v‖_B≤‖v‖_h≤Hmax‖v‖_B. For **mass-zero** v=(0,z), symmetric minimizing decomposition for the original base norm has equal masses with opposite spatial components, hence ‖v‖_h≤h₀‖v‖_B (stronger than Hmax). Positive continuation alone contracts:
Σ_b ‖v T_b‖_h ≤ γ ‖v‖_h, γ=1−1/Hmax <1,
because S h≤h−ξ≤γ h in dual order; use positive decomposition and infimum. This is not a claim normalized conditional state maps contract. It enables a summable *weighted* error across all prefix frontiers without requiring a uniform STOP probability.

## 2. Explicit support floor and optional smoothing

If every old **active** readout column c_b=T_bξ or τ (identically zero columns excluded) has uniform strict positive lower mass λ₀ on normalized cone, no support smoothing needed. Exact rational lower for c=(a,b) from dual positivity: if spatial squared dual norm s=Hrad bᵀG⁻¹b=0 use a, if a²=s>0 then zero, otherwise max(a−certified_upper_sqrt(s),(a²−s)/(2a)). All positive margins verified on the entire cone. Inactive readout zero everywhere gives zero T by cone pointedness; cannot be emitted under either unsmoothed process. If λ₀=0, absence of positive floor is genuine possibility of KL divergence for rounded laws; do not infer KL from TV alone.

Choose declared positive categorical fallback r over all symbols+STOP (uniform only when no base supplied), center reset state u=(1,0). For each emitting b define F_b=r_b ξ u (rank-one positive map). Its STOP is r_STOP ξ, all rows normalized. Optional η>0 transforms instrument by convex mixture
T'_b=(1−η)T_b+η F_b, τ'=(1−η)τ+η r_STOP ξ.
Cone preservation follows from positivity and convexity, no new SDP or arbitrary validity clipping. Explicit conditional support λ=(1−η)λ₀+η min_{old active columns}r_b>0. Every path positive under P is possible under Q. The mixture is in the unnormalized signed state update (marginalizing latent branch), not sample/replay a hidden independent fallback state. η=0 if original floor already positive. This smooths the raw law intentionally; its error is fully charged.

Let B₀=(1−r_STOP)h₀ be expected fallback emitted next h, C₀=max(0,1+B₀−hmin). For normalized x, exact old continuation h≤xh−1, so smoothed drift before rounding ≥1−η C₀. After previous Q quantizer (normalized cone state, base error≤δ, mass preserved), extra potential loss≤δ E. If g=1−η C₀−δ E>0, same nonnegative prefix-potential telescope yields
E_Q[L+1] ≤ Hmax/g = W, E_Q[L]≤W−1,
and Q proper a.s. STOP. This allows general old proper potential, no uniform old STOP needed. Implementation additionally verifies actual smoothed model potential h/(1−η C₀) with exact dual inequalities. Initial rounding error δ₀≤δ, can be0 exactly on dyadic grid.

## 3. Global expected conditional divergence and KL proof

Let a_w and b_w be unnormalized signed prefix states of original exact P and smoothed rounded Q. For prefix depth n define E_n^h=Σ_{|w|=n} ‖a_w−b_w‖_h. Actual rounded child differs from b_w T'_b by mass-zero e_{wb}, with h-norm≤h₀δ Q(prefix wb). The operator smoothing perturbation at positive b_w obeys
Σ_b ‖b_w(T_b−T'_b)‖_h ≤ η Q(prefix w) K,
K=Hmax−1+B₀,
by triangle over old continuation and fallback nonnegative h masses. Propagating state differences through the **old** positive T gives recurrence
E^h_{n+1}≤γ E^h_n +η K Q(L≥n)+h₀δ Q(L≥n+1).
Sum over n, use 1/(1−γ)=Hmax and E^h_0≤h₀δ₀:
Σ_{n≥0}Σ_{|w|=n}‖a_w−b_w‖_B
≤ (Hmax/hmin)[h₀(δ₀+δ E_Q L)+η K E_Q(L+1)].
Both initial/rounding terms benefit from mass-zero norm.

For each P-positive prefix w, write masses p=a_wξ, q=b_wξ>0. Original label-vector (all emitted symbols and STOP) unnormalized u=a_w I and actual smoothed rounded v=b_w I'. Label L1 difference ≤ ‖a_w−b_w‖_B+2η q by full old instrument contractivity and two proper distributions' distance≤2. Normalization comparison
p TV(P(next|w),Q(next|w))≤(‖u−v‖₁+|p−q|)/2
≤ ‖a_w−b_w‖_B+η q.
Post-emission rounding does not alter immediate label mass. Summing over all prefixes gives expected conditional-TV total bound
A(δ₀+δ E_Q L)+η B E_Q(L+1),
A=Hmax h₀/hmin, B=1+Hmax K/hmin.
For categorical probabilities p_i,q_i with positive q_i≥λ wherever p_i>0, KL≤(1+ln(1/λ)) TV. Proof for positive terms p_i>q_i: p_i ln(p_i/q_i)=(p_i−q_i)ln(p_i/q_i)+q_i ln(p_i/q_i)≤(p_i−q_i)(ln(1/λ)+1); discard negative terms, sum positive differences TV. Use rational L=1+ceil(log₂(1/λ)) as valid upper (ln2<1). Increasing finite censored prefix partitions (STOP retained, live suffix unobserved) have KL exactly equal to finite-depth conditional KL chain sum, by standard finite chain rule. For proper P,Q these partitions generate singleton complete finite words; log-sum and relative entropy finite-partition characterization give monotone limit to D(P||Q), so no unproved interchange of signed infinite log terms. Therefore
**D(P||Q)≤L [ A(δ₀+δ(W−1)) +η B W ].**
This is the exact certified expected whole raw log-loss upper. TV can additionally be bounded by previous base-norm full instrument telescope with extra 2η per approximate sampled step:
2TV≤δ₀+δ(W−1)+2ηW.
No implication of uniform conditional/per-prefix quality or Q||P with zeros.

## 4. Rate/precision from requested KL budget, finite construction

For explicit κ>0 nats, let g₀=1−η C₀. Since W=Hmax/(g₀−δE), generic δ₀≤δ sufficient condition solves exactly:
num=κ g₀−L Hmax η B>0,
δ≤min(1, num/(L Hmax A+κ E)).
With dyadic-exact initial δ₀=0, a simple stronger rational sufficient bound (δ²≤δ) is
δ≤min(1, num/(L A(Hmax−g₀+E)+κ E)),
zero denominator means δ=1. Both require positive drift (follows from these inequalities). Use exact dyadic grid of prior source and actual fixed/mixed payload price; build both analytic offered profiles, choose smallest whole bytes then named bits then p. Every accepted profile re-evaluates exact KL bound. No optimization claim over all possible metrics, smoothers, quantizers or physical runtime.

If λ₀>0 use η=0 directly; avoids unnecessary law perturbation. If λ₀=0 choose rational dyadic η=2^-k from k≥1. L grows at most linearly in k; η L→0, so num>0 eventually while g₀>0. This proves existence for **arbitrarily small κ** for any certified proper cone process, including variable reachable support. For width search on the declared dyadic smoothing menu, subsequent δ bounds are upper bounded by dropping nonnegative smoothing terms (g₀≤1,num≤κ), denominators monotone with L. Get lower bound on possible grid exponent p from strongest offered δ upper, including exact-initial p_min. Mixed-radix bits are a lower bound for either actual physical encoding; monotone coordinate ranges give safe future lexicographic payload bound. Stop once cannot beat actual incumbent primary (bytes,bits,p), no probability invented. Nontrivial Hmax>1 or E>0 ensures lower p tends to infinity as L grows; Hmax=1,E=0 implies emitted mass zero on whole cone, old active support only STOP and no smoothing necessary. Optional candidate cap returns feasible incumbent or unresolved; never false optimal. This is not a claim global optimal η or code across arbitrary representations. Frozen selected η, δ, route encoded explicitly so partial search can be restored **without reoptimization semantic change**. Base categorical probabilities encoded (uniform tag shortcut), source SCN1/2 certificate verified and mixed model reconstructed, actual drift and floor rechecked. SGK1 reader uses prior constant packed grid with rational actives. Source weights still variable-width; dynamic state bits O(d log(1/κ)) for fixed full-support source, and existence O(d(log(1/κ)+log log(1/κ))) in smoothing case for fixed model/constants (choose η of order κ/log(1/κ), δ similarly; proof asymptotic not measured universal runtime). No exact shadow. Coefficient/temporary arithmetic finite model-dependent; no GPU claim.

## 5. Actual root signed CP analytical price (no trajectories)

Existing generic99B SCN1 SHA336935bc944a12f7fe2ffdd513c57aa37f639c1b829fda784a0f1b542588df70 derived from root70B SHN1. Same fixed cone G=I₂,Hrad=1/256, proper h=(4,0,0), Hmax=hmin=4,E=0. Exact support floor1/16 on all original active readouts (rotation and STOP1/4, four resets≥1/16). Thus no smoothing, A=4, L=5. Explicit analytical comparison κ=1/100 nats, **different quantity from previous .01 TV/horizon contract**, no fit:
- Generic δ=1/8000, p=18, q=1/262144, initial exact, certified D(P||Q)≤3/400=.0075nat, joint TV≤3/16000.
- Strong exact-initial alternative δ=1/6000, p=18, same named physical bits and KL≤.01, no width gain. Select generic first on equal primary payload (stronger certificate).
- Actual signed grid indices±16384, 16+16=32 named bits, mixed radix31 both 4B, select bit lanes. All-grid completed integer matvec upper58 named bits; no accumulation of precision with horizon, only exact current quantized state. Source model remains99B; SGK1 full checkpoint **113 bytes** including source, declared KL, uniform base tag, frozen η/δ/profile. SHA354977d9de4e63b7d0918b5b9bb4e98861b5154800132e67afddd7ad259afc31, actual hex saved. Loader verifies chosen profile and frozen code exact, initial raw law and state restore exact. Whole prep/check .01058s. No old long path rerun, no measured inference speed or empirical NLL.
- Prior whole TV target .01 required20bits; stronger expected logloss target .01nat32bits, not directly units-comparable. Exact previous 1000-step state6901bits different exact/per-prefix contract; no unsupported claim of universal matched-quality improvement.

## 6. Single necessary support-zero smoothing branch control

Authorized theorem-driven one-symbol boundary rank-one operator in the same spatial cone Hrad=1/256, G=I. Readout c=(1/4,−4,0), reset u=(1,1/16,0), initial center. Emission mass becomes exactly zero after one token, teacher raw law exactly {empty3/4, one token1/4}, STOP uniform lower1/2. No fit or workload family. Original36B SCN1.

At requested κ=1/100nat, old active support λ₀=0; actual smoothing search26 dyadic trials/26 certified profiles, proved future primary-width lower stops. Chosen η=1/32768, λ=1/65536, L=17, h=(2,0,0), Hmax=hmin=2,E=0; δ=2821/13926400, exact initial, p=17, 15+15=30 named bits/4B, complete teacher KL upper .01nat, whole TV upper4521/27852800. SGK1 portable55B SHA b520d6d163f429ba6edf339630878c5ddb5d28f8b978efa23193bea2a706169e; frozen reload returns identical η/grid and exact current reader law. Actual rounded masses Q(empty)=98303/131072, Q(one)=2147516415/8589934592; Q can emit two tokens with positive mass. Independent direct rational log upper using ln x≤x−1 on the exact two-word teacher support gives D(P||Q)≤805363711/211107306143745 < .01nat. This verifies previously unexecuted support-zero smoothing and proper reader, not another efficacy test. Unit .00880 s.

Artifacts pretrain_native_signed_kl_20261231.py, pretrain_native_signed_kl_test_20261231.py / _test_result_20261231.json (existing root analytical cost and full portable113B hex), pretrain_native_signed_kl_zero_test_20261231.py / _test_result_20261231.json (single necessary derived boundary control), this report. Shared dependencies previous signed cone/grid and W varint. No new corpus or external execution.
