# Certified raw-register likelihood via shared scaling and sparse injections

This is an independent evaluator for the actual raw-register-v1 checkpoint format developed by the training agent, not a second trainer or a quality claim. The general mechanism applies to any nonnegative latent mass update with a shared multiplicative scale on a bank of untouched states plus a sparse set of additions, and a maintained exact sum. It does not automatically apply to an open associative-memory state when writes branch into many distinct full dictionary roots. If structural preconditions fail, use the generic finite evidence DAG / partial expansion evaluator, not this fast formula.

## Exact invariant, in actual raw-byte model

One raw byte x is observed. The context background b is the rational KT root followed by Witten–Bell interpolation with integer counts. Gates emission e and write w are rational tied leaf weights; all candidate gate/tree changes use current prefix features and affect every occurrence. The previous latent register is either null or one retained byte. Null state emits background b; nonempty key y emits g+e 1[y=x], where g=(1−e)b. After observing x, retain old state with probability 1−w or write x with probability w.

Let N be unnormalized null mass, A=Σ_y a_y the unnormalized total of all nonempty states, and a=a_x. Initial N=1,A=0. Observed mass before transition E=b N+g A+e a; transition preserves total E. Set u=(1−w)g and

v=(1−w)e a+w E = e a+(w b)N+(w g)A.
N'=(1−w)b N,
A'=u A+v,
a_x'=u a+v,
a_y'=u a_y (y≠x).

These follow by collecting the exact joint emission-transition paths, including both keep/write paths to x. All evaluated terms nonnegative; no subtractive normalization or posterior residuals. At the end N+A equals the raw evidence likelihood. The total A is updated directly rather than summing key mass values.

Maintain prefix common factor P_t=∏ u after last zero-scale reset, and per-key last actual m and saved P_after_last; when current key has a live entry, its current mass equals m·P_t/P_after_last. Otherwise it is exactly zero. Compute and store its updated actual value, then the updated P. If u=0 exactly, all non-updated keys are zero; increment epoch, reset P=1 and record the current key in new epoch (lazy invalidation). At p-bit finite arithmetic do not treat small u as zero; exact zero status follows from rational numerator. V1 has e<1 by checkpoint contract and zero u iff w=1. Old entries in finite 256-key table stay bounded; a generic unbounded-key implementation must account for stale storage and reclamation.

Thus a scalar operation count independent of number of active byte states per consumed byte (plus actual background/tree computation and dictionary/index costs); not a constant bit complexity result. Exact rational mass denominators divide the product of per-step common kernel denominators, so an exact long-document numerator/denominator may have Θ(sum of denominator bit lengths) bits; intermediate reduced ratio and prefix products likewise grow. All arithmetic, gcd, dynamic exponent storage and input scans must be charged. A stream implementation needs live key state plus source model/input and context; this reference materializes exact per-byte coefficient tapes for independent controls, which costs O(T) records in addition to model data and live keys.

## Outward arithmetic capable of certifying exact accepted edits

Encode a nonnegative endpoint as normalized p-bit integer mantissa times integer power of two, or exact zero. Each endpoint separately rounded toward lower or upper; no hardware exponent underflow for valid checked exponents. Explicit integer exponent bounds checked; no assumed infinite-precision free scalar. Multiplication uses exact mantissa product followed by normalization. Division uses p+1 shifted mantissa quotient and directed normalization, denominator lower endpoint strictly positive. Addition aligns smaller exponent to larger with directed floor/ceil, then normalizes; for disparity ≥p discard lower contribution or charge one upper unit immediately, without building huge shifts. Rational constants use exact BigInt n/d and directed integer quotient, not float estimates or subtracting approximate gate from one. For intervals, use monotone endpoint pairs (division uses opposing denominator endpoints). Every arithmetic primitive is tested against exact rational results. Comparing normalized endpoints by exponent and mantissa is exact.

Precision proof (natural logs, positives; exact zero handled separately): let c_p=−ln(1−2^{1−p}), p≥2. One significant-bit normalization has multiplicative log distortion at most c_p. Directed exponent alignment for a sum loses/adds less than one unit relative to the larger normalized operand, hence error relative to the positive sum ≤c_p, not relative to the tiny operand; with normalizing, add ≤2c_p. Multiply ≤c_p. Divide and exact-rational lift ≤2c_p. For outward interval I of exact x>0 define error E_I=max(ln(x/lo),ln(hi/x)); addition propagates max input errors plus its rounding error, product/division propagate sum plus rounding.

For actual recurrence (implemented unsimplified v formula above, proving it conservatively), b,e,1−e,w,1−w lifts each ≤2c_p. g has error ≤5c_p, u ≤8c_p. Every P multiplication costs ≤9c_p, so any positive epoch prefix after ≤T bytes has error ≤9T c_p. Retrieving a saved key with P/P_last introduces ≤(18T+3)c_p in addition to stored mass error. Let M_t be maximum error of stored N,A and actual key values. E's three terms and two sums have ≤M_t+(18T+10)c_p; v ≤M_t+(18T+15)c_p. Updated N,A,m_x have max error ≤M_t+(18T+17)c_p. Zero-scale reset is exact and starts a new P=1. Final N+A yields bound B_T c_p, B_T=T(18T+17)+2. For independent docs take product and add per-doc errors plus one multiplication per doc, i.e. B=Σ_d [T_d(18T_d+17)+3]. Since c_p≤2^{2−p}, a sufficient precision for requested per-score natural-log error η>0 is p≥max(2,2+ceil(log2(B/η))). For η=2^−k this integer bound is computed exactly by bit length. This is a conservative worst-case guarantee, not a proof actual error attains it. A ratio of two individually enclosed scores can have twice that log error. Exact rank acceptance compares lower(new)>upper(old); if unresolved, increase allowed precision/replay, or report ambiguous/tie. No tolerance silently reclassifies a loss. Exact best-candidate identity versus strict-improving update versus exact score vector are separate contracts.

## Verification and measured evidence

The source is `raw_register_certified.mjs`. Node module exports prep, directRat, lazy, intervalOps, scoreRawRegister, certifyImprovement; the API requires explicit precision or etaPow (per-score log error target 2^−etaPow). CLI runs fixture regression. Independent full-state exact rational forward sum uses explicit keep/write branches and no trainer's posterior values; lazy rational result matches. The actual training fixture `register_fixture.json` has FOUR ASCII doc templates repeated as a list four times, i.e. 16 separate resets, 160 bytes; do not concatenate. Concatenating each template into longer docs changes the model input and gave different scores, caught during independent review. Actual exact rational values matched trainer's before/after log display:

- before −507.93000647156646 nats;
- after −413.51525682758574 nats;
- exact rational likelihood ratio has numerator 584 bits, denominator 448 bits; approximate log ratio +94.41474964398054 nats.
- p=37 directed ratio interval [79580233950·2^100, 79580234981·2^100] (exact dyadic endpoints), lower >1, so simultaneous gate/representation edit strictly increases training likelihood. Approximate display log bounds +94.4147496377444 to +94.41474965069989.
- Synthetic 38 exact full-state/lazy checks (including actual before/after), 1,218 independent interval enclosure checks, 99 exact zero-scale epoch resets; use explicit zeros, near-zero probabilities, disparate exponents, rational KT/WB, gate trees and unused/tied choices. No out-of-training quality claim.

Hosted V8 diagnostics, not benchmarks of real GPU/training: 2,048 bytes all key diversity, p=49, tape construction 16ms, lazy 73ms, explicit interval DP 2,114ms; 9 epoch resets, 256 keys. Both interval scores overlap (exact mathematical proof of enclosure does not depend on overlap). 20,000-byte stress with extremely small u≈b·2^-40 (holds exact gates), p=55, prep102ms/lazy871ms, 7 keys, valid final exponent −475397, no floating exponent underflow. Log display may collapse narrow bounds via host double; do not infer exact zero-width. Compiler/input, native GPU and all-training quality/cost not measured. Full recorded result:

{
  "nExact": 38,
  "nBounds": 1218,
  "nEpoch": 99,
  "actual": {
    "docs": 16,
    "bytes": 160,
    "precision": 37,
    "beforeLog": -507.93000647156646,
    "afterLog": -413.51525682758574,
    "logRatio": 94.41474964398054,
    "ratioBounds": [
      [
        "79580233950",
        100
      ],
      [
        "79580234981",
        100
      ]
    ],
    "ratioLogBounds": [
      94.4147496377444,
      94.41474965069989
    ],
    "exactRatioBits": [
      584,
      448
    ],
    "strictAccepted": true
  },
  "stress": {
    "bytes": 2048,
    "precision": 49,
    "preparationMs": 16,
    "lazyMs": 73,
    "directMs": 2114,
    "epoch": 9,
    "maxKeys": 256,
    "lazyLogBounds": [
      -13323.295358444331,
      -13323.295358444315
    ],
    "directLogBounds": [
      -13323.295358444335,
      -13323.295358443647
    ],
    "longBytes": 20000,
    "longPrecision": 55,
    "longPreparationMs": 102,
    "longLazyMs": 871,
    "longExponentBounds": [
      -475397,
      -475397
    ],
    "longLogBounds": [
      -329482.38110480446,
      -329482.38110480446
    ],
    "longEpoch": 0,
    "longKeys": 7
  }
}

## Native implementation decision (not a paid launch)

Critical useful operation is one exact evidence update (or a certified strict-improving winner) for the same normalized raw kernel and actual trainer consumer. The stream recurrence can use simplified v=e*a+(wb)N+(wg)A. For a fixed teacher-forced document and gate program, all u_t depend only on observed context/time and candidate, so compute prior occurrence index last[t] of x from raw tape once, and segmented prefix products P_t (epoch resets at exact zero). If same epoch and prior key exists, r_t=P_t/P_(last[t]+1), else r_t=0. Can precompute r_t via parallel segmented scan plus ratio kernel; then stream a=r_t*m_x, v as above, update N,A,m_x. Final critical path has 7 products and 4 sums using already prepared coefficients, one key-state read/write, no per-byte serial division. But scan/ratio, actual gate evaluation, coefficient/tape materialization, extra O(T) buffers and traffic are not free. Compare against a fused sequential lane holding last-key prefix interval and computing ratio when needed. In exact, interval, and exploratory floating implementations the semantic evaluator is the same function; rounding of associative scan changes enclosure widths but not validity, precision proof must charge actual operation paths.

Parallel layout: one lane per independently reset (document,candidate) job if sufficient concurrency; neighboring candidate lanes on same observed document share x and gate context, key-major SoA workspace coalesces state access. Store N,A in registers, prefix if fused; key records include actual mass (mantissa+exponent) and saved prefix or prior tape index, with epoch/init validity; memory/occupancy/copy/reclamation assessed from actual dimensions. For span/dictionary roots, only use shared-scale scorer if structural proof remains valid, otherwise explicit DP/partial frontier. No forced dummy state width or hardcoded block count. NVIDIA official CUDA Math API lists directed round-down/up single and double intrinsics (https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html and https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__DOUBLE.html). A native normalized mantissa path can use these with separately checked integer exponents; verify normalization and exponent alignment operations and disable unsafe approximate/FTZ changes. Choose hardware p=24/53 only if actual certificate or requested error contract is met; unresolved ties need larger exact CPU/reference or native multiword arithmetic. Exact rational background outward conversion must be priced and verified. No CUDA implementation or throughput measurement yet.

Do not rent an accelerator solely to benchmark the synthetic v1 scorer. Current v1 active CLUTRR did not beat its WB background (training agent/critic evidence), and new latent span kernel may not share this structure. First profile the actual accepted unified training workflow on same raw documents and quality, including parse/background generation, posterior statistics, proposals, candidate verification, state transfer/commit. If scorer is material and fused-vs-scan decision may change end-to-end selection, conduct a timed GPU comparison with actual document lengths/candidate parallelism, measured compilation/setup/memory/traffic and result verification. Full ledger includes rental price/time rounded per provider, upload, disk/host/VRAM, cleanup, and CPU oracle; budget never assumed free. No prediction of 10k tokens/s or 70B parity.

Independent critic PASS on exact recurrence and conservative error bound, including positive denominator, exact epoch reset and exponent alignment.
