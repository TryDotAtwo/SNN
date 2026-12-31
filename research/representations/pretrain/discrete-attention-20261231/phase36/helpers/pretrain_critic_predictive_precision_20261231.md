# Sharp physical precision exponent for a fixed finite predictive hull

Independent continuation of canonical predictive convex hull and rank-bounded ticket re-barycentrization. No data. This is a physical bit lower and matching-order upper for a meaningful general interface, not a claim for all models with a fixed initial state.

## Contract and lower bound

Let C=conv{v_i}_{i=1}^m be full finite pure-state predictive law hull, arbitrary normalized prior mixture may be supplied to encoder, same fixed raw model/query law. Complete predictive span rank d, so affine dimension r=d−1. Take canonical independent word coordinates (empty word fixed1 plus r nonempty observations) from the previous theorem. Coordinate map injective on predictive span; C projects to full-dimensional compact polytope in [0,1]^r.

Suppose deterministic encoder or any hard per-outcome randomized encoder stores a state from a codebook of at most 2^b states, and every encoded input's decoder law has total variation error≤ε against its exact future law. No assumed linear encoder, no coordinate restriction on decoder law. For each stored state s, its decoder gives a fixed vector of r cylinder probabilities. TV≤ε implies each coordinate error≤ε. Thus the 2^b sup-norm cubes of side2ε centered at these vectors cover C. By volume and a single nondegenerate simplex inside C with determinant Δ (take d affinely independent vertices in basis coordinates),

2^b ≥ Vol_r(C)/(2ε)^r ≥ |Δ|/[r! (2ε)^r].

This is exact robust lower bound; negative bit bound clamped to0. For finite-horizon output law, the same proof applies if all selected word lengths≤H. Input prior arbitrary over full C, not merely a single initial law or reachable history subset. No claim for expected error under an unspecified prior; a fixed finite physical codebook and hard worst-case uniform guarantee. Physical model parameters/decoder construction are separate shared costs; lower concerns changing state information.

## Constructive matching-order upper

Any f∈C is exact convex mixture of ≤d extreme vertices by previous canonical lex basic decomposition. Positive D-ticket projector with active k has rounded f'=λf+(1−λ)g as a proper future law, λ=(D−k+1)/D, since weights dominate λ times original coefficients and nonnegative remainder sums1. Therefore **instantaneous state-representation error** in full exact-continuation law TV(f',f)≤1−λ≤r/D, not just coordinate errors. Use D≥max(d,ceil(r/ε)). This is a proper exact continuation decoder from the stored ticket state; if one keeps re-rounding forever, additional errors need separate accounting.

For H future symbols with the same canonical re-barycentric deflection after each observation, earlier all-future prefix domination gives Q_H≥λ_min^H P_H for every complete H-word. Hence joint TV≤1−λ_min^H≤Hr/D. Choose D≥max(d,ceil(Hr/ε)). This is a finite fixed horizon full generated-law guarantee, not same greedy outputs or infinite-path uniform bound. For r=0 hull singleton, no state precision needed.

Number of possible positive-ticket vectors with ≤d nonzero entries and total D is
M(m,d,D)=Σ_{k=1}^{min(m,d,D)} binom(m,k) binom(D−1,k−1).
Fixed-width bit state ceil(log2 M), exact rank/unrank below. For fixed m,d, and fixed H if considering finite rollout, as ε→0 the leading term k=d scales D^{d−1}. Combined with volume lower, the optimum uniform physical state precision has sharp asymptotic exponent

b*(ε)=(d−1) log2(1/ε)+O(1).

Both the lower shape constant (simplex determinant) and the upper combinatorial constant (m,d and horizon) are material at actual low bit budgets. They need not be small. Cannot extrapolate this O(1) uniformly across architectures, growing d/m, or exact ε=0. Full raw process can have arbitrary smaller reachable hull from fixed initial prior; infinite reachable hull and initial-law equivalence caveats remain. This establishes meaningful representation-independent precision scaling for the declared hull, not universal LM capacity.

## Exact codec and controls

Encode active sorted IDs S of size k, positive integer tickets t_1..t_k (sum D). Block offset sum prior k bins. Subset colex rank Σ_i binom(S_i,i+1). Ticket composition rank via zero-based cut positions c_i=(t_1+…+t_i)−1 for i<k, a (k−1)-subset of D−1 slots; same combinadic. Combined rank offset + support_rank binom(D−1,k−1)+composition_rank is bijective over 0..M−1. Decode using inverse combinadic binary search and cut differences. Charge actual integer widths/computation and shared hull/kernel/LP; fixed bit state class not automatically fastest. Direct sparse IDs+tickets or dense native representation may beat rank codec in wall time.

Companion /agent_notes/pretrain_critic_predictive_precision_20261231.py: exact Fraction determinant and bit lower, code enumerator/rank/unrank with no large aligned probability denominator, 15,988 exhaustive small physical ticket states across m,D,d roundtrip and complete contiguous IDs PASS. Manufactured hexagon d=3/m=6 example with simplex lower and H=16 optional rollout: for ε=2^-4,-8,-12,-16, respective static [lower_bits,upper_bits]=(0,14),(8,22),(16,30),(24,38), finite H16 upper22,30,38,46. Geometry lower/upper slope 2 identical, fixed 14-bit gap in small ε examples. Example only, not actual measured language quality or memory speed. Select representation only if full cost and actual geometry worthwhile.
