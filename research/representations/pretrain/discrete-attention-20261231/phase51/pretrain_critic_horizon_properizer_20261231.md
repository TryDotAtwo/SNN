# Universal finite-mean properization with near-logarithmic raw likelihood regret
2026-12-31. Independent source-only theorem and exact controls. This remedies the almost-sure STOP obstruction without assuming any feature, memory, or arithmetic representation. It is distinct from a uniform probability floor on all raw symbols.

## Exact universal prefix-only tradeoff

Let Q(y|h) be any locally normalized causal law on a finite raw alphabet plus a separate STOP. It may produce an infinite raw string with positive probability. A known causal wrapper may modify prediction at the current output prefix, with private randomness and state, but cannot query Q on future/off-path prefixes, inspect Q's hidden representation to learn future behavior, or emit retroactive symbols. For every Q it must satisfy:

- expected number of emitted raw symbols at most M (the terminal STOP draw is separate);
- for every finite word w of length n with positive original complete probability P_Q(w), wrapped complete probability at least 2^(-r(n)) P_Q(w).

Here r(n) is a declared nonnegative regret envelope in bits. Set a_n=2^(-r(n)) and define its smallest nonincreasing majorant s_n=sup_{m>=n} a_m for n>=1, s_0=1. Then **a universal prefix-only wrapper exists if and only if**

    sum_{n>=1} s_n <= M.

The statement concerns mathematical existence; an exact implemented wrapper requires a computable admitted survival sequence. For nondecreasing r, s_n=a_n. For arbitrary r the majorant is necessary, not an extra arbitrary smoothing choice.

**Necessity (any such wrapper, not only an independent horizon):** Fix one raw symbol z and Q_infty which always emits z, never STOP. For each n, define Q_n identical along z^0,...,z^(n−1) but STOP with certainty at prefix z^n. In Q_n the complete string z^n has probability1. Since the wrapper observes only local predictions on the actually emitted prefix, its probability of reaching z^n is identical under Q_n and Q_infty. It must be at least 2^(-r(n)), because full target probability cannot exceed reach probability. These reach events are nested in Q_infty, thus their probabilities are at least s_n. Expected emitted length under Q_infty equals sum of all length-tail probabilities, at least the sum of these particular reach probabilities. It must be at most M. This remains true if Q is restricted to everywhere positive a.s.-terminating laws: for each finite N use a common proper geometric reference whose z probability is 1−epsilon and compare models identical up to n≤N whose STOP probability at n is 1−epsilon. All the lower bounds tend to the deterministic ones as epsilon→0; then let N→infinity (potential later values in s_n also approximated by finite maxima). No nontermination reference or zero support is therefore essential to this lower bound. A wrapper allowed to examine future predictions or model-specific structure need not satisfy that particular indistinguishability argument.

**Sufficiency:** Let H be independent of Q, a nonnegative integer forced maximum raw length with survival S_n=P(H>=n)=s_n (finite expected H gives S_n→0). Generate from Q until it naturally stops or the horizon forces STOP. Equivalently, upon actually emitted prefix h of length t with S_t>0, set R_t=S_(t+1)/S_t and

    Qhat(y|h)=R_t Q(y|h),                 y != STOP,
    Qhat(STOP|h)=(1−R_t)+R_t Q(STOP|h).

For an unreachable S_t=0 prefix the wrapper may define STOP with probability one. The raw law is locally normalized, and emitted length <=H a.s., E length <=sum S_n≤M; therefore it is a proper finite-string law even when Q is not. For any original complete word w of length n with original final STOP conditional p>0,

    P_hat(prefix w) / P_Q(prefix w) = S_n,
    P_hat(complete w) / P_Q(complete w)
      = S_n * [R_n+(1−R_n)/p] >= S_n.

For an old zero-probability complete path the wrapper may create STOP mass, and its relative ratio need not be defined. Censored raw observation (no STOP event) has exactly the prefix ratio. These identities follow by telescoping all nonSTOP factors. A batch of independent document resets has the product of these ratios. Complete exact scored change therefore needs only each doc length and its actual original final conditional STOP probability; no all-use path approximation, no unrelated model rewrite. Intermediate row probabilities on all nonSTOP symbols maintain their original relative proportions.

## Explicit finite-mean exact rational tail

For n>=1 let k=floor(log2 n). Use

    S_n = 2^(1−k)/[(k+1)(k+2)],  S_0=1.

This is positive, nonincreasing, and constant on each dyadic interval 2^k≤n<2^(k+1). Its exact infinite mean is

    sum_(n>=1) S_n
     = sum_(k>=0) 2/[(k+1)(k+2)]
     = 2,

by telescoping. A bit counter gives k; in the unshifted case hazard occurs only at t=2^k−1, k>=1, where R_t=k/[2(k+2)]. All other R_t=1. These are exact integer/rational values, not numerically fitted schedules.

Pointwise raw complete logloss overhead is at most

    −log2 S_n = k−1+log2[(k+1)(k+2)]
              = log2 n + 2 log2 log2 n + O(1)

as n→infinity. A cap can be shifted to protect short paths: adding deterministic L to H has mean L+2 and survival S_(n−L) past L. Scaling H by positive integer L gives mean 2L and survival S_ceil(n/L). The implemented exact rational cap M>0 selects by requirement:
- M<2: use H=0 with probability 1−M/2, else the base horizon, giving E H=M.
- M>=2: let L=floor(M−2), alpha=M−2−L. Mix L+H0 and L+1+H0 with weights 1−alpha and alpha. Mean is exactly M, no arbitrary rounding or wasted fraction. All raw paths of length <=L+1 are protected from forced earlier stopping; longer lengths have exact mixture survival. The extra STOP hazard at that boundary can only improve complete probability.

One rational cap stored in actual HZN1 (4-byte tag+two canonical varuints) defines the schedule. If cap is caller-supplied rather than learned, it remains declared interface/metadata, not an unpriced tunable knob. Runtime needs current raw length (or a sampled independent horizon), bit length, and exact hazard arithmetic at the appropriate events; counter/exact arithmetic costs and underlying model weights/state are separate. No constant-memory or wall-time theorem. For very large t the reference computes rational survival using O(log t)-bit integers; the simple unshifted hazard formula avoids calculating the large survival itself. E emitted length<=M only bounds total expected runtime when one also has a valid per-step cost envelope; it is not a hard memory or runtime cap. Every finite path still has positive survival, so full-support Q remains full-support on every finite raw continuation and STOP.

## Optimal order, and difference from constant reserve

General uniform expected-length bound by itself implies pointwise lower log2(n/M) on the worst-case complete-string regret: for deterministic original length n, any wrapped probability of that word <=P(length>=n)<=M/n. This applies even to wrappers with full model inspection. The stronger universal prefix-only theorem forbids a fixed additive constant above log2 n for *all lengths*, since sum 1/n diverges. More precisely all demanded exponents must have summable nonincreasing survival majorant. The displayed dyadic tail has near-logarithmic overhead, not a claim that its 2 loglog term is uniquely optimal: other convergent tails can trade constants and iterated logarithms. No finite mean is possible with the uniform envelope log2 n+log2 log2 n+O(1), either.

Constant forced-STOP probability rho>0 yields survival (1−rho)^n and at most (1−rho)/rho expected emitted symbols. Its worst-case pathwise logloss grows linearly, exactly −n log2(1−rho) on original deterministic nonSTOP paths followed by certain STOP. A constant reserve of positive base B can be useful for other objectives (smoothing, lower mass on every symbol, robust state laws), but gives a linear worst-case multiplicative-floor regret. Here the independent horizon affects only stopping, retains relative nonSTOP probabilities, and provides the exact summable-hazard framework without requiring B's uniform STOP floor. It cannot repair zero nonSTOP support or certify semantic quality. The source's actual raw likelihood change should be compared with such reserves on a declared resource contract, not inferred from these bounds alone.

## Verification and price

`pretrain_critic_horizon_properizer_20261231.py` contains the exact rational wrapper, complete/censor batch ratio, portable HZN1 reader/writer and independent raw-prefix replay controls. Six declared rational caps 1/3,2,5/2,11/3,20,1000 produce 6,6,6,6,6,7 actual additional bytes respectively. 17,857 exact assertions across 511 constructed complete raw words per cap, full conditional normalization, 399 telescoping dyadic sums, 256 exact sparse hazards, nested survival, actual-code parity, and high-length 2^120 arithmetic. CPU ~2.281s for this tiny control, not a natural model training/inference benchmark. No raw corpus or GPU and no heldout score rerun.
