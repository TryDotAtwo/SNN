# Joint unknown prefix and reusable operation laws from two matched unsegmented exposures

Completed 31 December 2026. This is the substantive bridge beyond known-body latent onset transfer: both the latent prefix/type joint law and body law are unknown, and neither internal boundary is observed. Two externally observable matched repeat exposures suffice under an exact algebraic condition. No new data, no prior FIT/reserve, only constructed raw population laws. Prior relevant context: Hsu–Kakade–Liang (2012) latent topology unmixing, Vandermeulen–Scott grouped mixtures (2015/2016), earlier repeated-source exact rank theorem, its positive one-context gauge and known-body onset deconvolution. The free-word leading monomial and simultaneous diagonalization arguments are standard ingredients, not priority claims.

## Model and information source

Let a finite alphabet Σ and proper body laws Q_z on nonempty words be unknown, and A_z(h)≥0 unknown joint mass of latent type z and prefix/history string h (including empty), Σ_z,h A_z(h)=1. For a supplied observable repeat exposure r, emit the prefix h and r independent consecutive draws from Q_z with no visible cuts. Assume the true conditional raw law in two observed regimes is

  P_1 = Σ_z A_z Q_z,        P_2 = Σ_z A_z Q_z²,

products being noncommutative word convolution, **the same** unknown A,Q in both regimes. Repeat count is an observed coarse experimental/context variable, not inferred gold parse or a hidden answer; this matched-regime premise is essential. No claim arbitrary unstructured raw corpora inherently provide such exposures. For unconditional modeling the exposure distribution/onset framing is a separate cost; this is a proper conditional model.

Assume each A_z has common minimum positive-mass degree δ≥0 (each type has positive total mass), each Q_z common minimum word degree ell>0. Let a_z=(A_z)_δ and q_z=(Q_z)_ell be the *actual unnormalized* leading homogeneous polynomials over free words. Both leading column sets are linearly independent. If observational rank conditions fail, this is not a theorem of impossibility for other latent architectures.

## Leading source and prefix discovery

The observable shortest raw degrees L1,L2 satisfy L1=δ+ell, L2=δ+2ell. Hence ell=L2−L1 and δ=2L1−L2, learned from exact complete raw laws, not supplied cut positions. At the shortest second-exposure grade, boundaries happen to be uniquely determined by length alone. Normalize leading prefix/body vectors ā_z=a_z/n_z, qbar_z=q_z/m_z, with n_z=||a_z||_1 and m_z=||q_z||_1. The observable P2 minimum tensor is

  T = Σ_z u_z ā_z ⊗ qbar_z ⊗ qbar_z,       u_z=n_z m_z².

Each leading prefix word x defines a slice M_x=Qbar diag(u_z ā_z(x)) Qbar^T. Summing x yields positive pooled rank k (hidden type count learned); choose independent coordinate basis and jointly diagonalize the restricted M_x times pooled inverse. Prefix normalized columns independent and distinct, so normalized diagonal signature vectors ā_z(x) are separated and all joint eigenlines one-dimensional. Lift using pooled cross block, normalize columns to sum1, and recover Qbar exactly up to permutation. Then diagonal slice weights recover u_z and ā_z by column normalization. This is the earlier unmixing algebra applied to an **initially unobserved prefix**, only uniquely cut in the shortest raw grade.

P1 minimum tensor is Σ_z v_z ā_z⊗qbar_z with v_z=n_z m_z. Both independently known column sets injectively recover v_z using respective left inverses. Actual leading masses separate algebraically m_z=u_z/v_z and n_z=v_z²/u_z; no future total normalization/root ambiguity. Verify all minimum coefficients and total predicted masses for omitted zeros. Thus a_z,q_z, hidden type count and both minima are recovered from the two whole raw laws. The code exact rational; theorem valid over real probability law. If δ=0, independent prefix leading vectors allow at most one type.

## Exact higher-degree kernel and constructive joint inverse

Suppose all latent source/prefix homogeneous grades below relative extra degree d>0 are recovered. At raw degrees L1+d and L2+d, subtract the products of recovered lower coefficients. Terms with two unknown higher-grade factors have excess≥2d>d, so remaining homogeneous residual maps are exactly

  R1 = Σ_j (X_j q_j + a_j Y_j),
  R2 = Σ_j (X_j q_j² + a_j(Y_j q_j + q_j Y_j)),

where X_j=(A_j)_(δ+d), Y_j=(Q_j)_(ell+d) unknown. These are **linear** in the signed homogeneous polynomials X,Y at this grade; no false probability truncation. Let right block dual φ_j of leading q's satisfy φ_j(q_i)=1 if i=j, else0; define right contraction ∂φ_j on the last ell symbols. Let left block dual ψ_i of a's be analogous on first δ symbols (δ=0 allowed for one type). Independent leading columns guarantee these duals.

Define Z_(i,j)=∂φ_j Y_i (degree d), U_j=∂φ_j R1, and

  W_(i,j) = ∂ψ_i [∂φ_j R2 − U_j q_j].

Contraction removes only last ell symbols of a product. For terms ending q_j it selects that latent leading block; when last factor Y is unknown it still gives Z. Therefore

  U_j = X_j + Σ_i a_i Z_(i,j),
  W_(i,j) = q_i Z_(i,j) − Z_(i,j) q_j + 1_(i=j) Y_i.

Recover the part of each Y orthogonal to the chosen suffix decomposition by

  Y_i^perp = ∂ψ_i (R1 − Σ_j U_j q_j).

Indeed this subtracts all suffix projections; X_j q_j vanishes and leaves Σ_i a_i(Y_i−Σ_j Z_(i,j)q_j). Then for every i≠j solve the cross free-algebra Sylvester equation

  q_i Z_(i,j) − Z_(i,j) q_j = W_(i,j).

For diagonal, use Y_i=Y_i^perp+Σ_j Z_(i,j)q_j to cancel the unknown diagonal's right product:

  q_i Z_(i,i) = W_(i,i) − Y_i^perp − Σ_(j≠i) Z_(i,j) q_j.

Left multiplication by a nonzero polynomial is injective in a free algebra (leading monomial product nonzero). Recover diagonal by exact left division, then Y_i by decomposition and X_j by the first equation. Replay both full residuals exactly.

**Kernel characterization:** in the homogeneous signed kernel R1=R2=0, Y_i^perp=0, U_j=0 and every off-diagonal Z_(i,j) is a homogeneous intertwiner q_i Z=Z q_j. The diagonal equation and cancellation by nonzero q_i give Z_(i,i)=−Σ_(j≠i) Z_(i,j). Conversely any such off-diagonal intertwiner collection, with these diagonals, defines
  Y_i=Σ_j Z_(i,j) q_j and X_j=−Σ_i a_i Z_(i,j).
Direct substitution cancels R1. In R2 each off-diagonal q_i Z_(i,j)=Z_(i,j)q_j cancels the q_j² term, remaining total is Σ_i a_i q_i(Σ_j Z_(i,j))q_i=0; diagonals give this same cancellation. Projecting last body block of Y_i recovers each Z by φ_j, so the correspondence is injective. Hence the residual map at degree d is injective **iff** every cross homogeneous intertwiner space of degree d is zero. Its kernel dimension is the sum of dimensions of these independent off-diagonal spaces.

This exact criterion concerns the grade-linear inverse. If an intertwiner exists, positivity/normalization and later raw grades could still eliminate the signed ambiguity; no claim of full two-regime nonidentifiability from a kernel alone. If no intertwiners at every degree, induction proves exact global identification of both A,Q (up to one permutation) in the declared full-leading-rank matched-exposure class, for arbitrarily long word laws. Consequently all future repeat exposures r≥1 are determined without a fitted answer table. If complete positive finite raw laws are given, support of every higher A and Q coefficient must add to the first raw law with the corresponding type's positive leading counterpart; its maximum extra grade is at most max|support P1|−L1. Thus finite linear uniqueness through the necessary grades suffices for a complete finite model. Partial input horizons H1,H2 identify grades through min(H1−L1,H2−L2) when the needed maps injective; only those common verified raw grades are claimed. Whole law replay verifies positivity and stochastic normalization.

## Adaptive sparse all-degree certificates and exact finite fallback

Let u and v be leading monomials of q_i,q_j in a multiplicative lex order for homogeneous words, c_i,c_j their nonzero coefficients. For any nonzero homogeneous Z with largest monomial w, the competing leading monomials are uw and wv. If distinct, maximum cannot cancel. If equal, the coefficient difference is (c_i−c_j) times the leading coefficient of Z. A solution of word equation uw=wv with |u|=|v| implies u,v are cyclic rotations: iterate u^n w=w v^n and compare the corresponding periodic tails after the shift |w|. Therefore either c_i≠c_j or u,v not cyclic conjugates is an all-degree certificate of no cross intertwiner. This suffices even for equal leading word but unequal leading coefficient. For ell=1 independent q_i,q_j, choose as lex greatest a byte where their coefficients differ: both positive unequal gives unequal leading coefficients, or one absent gives different nonconjugate one-letter words. Thus the theorem covers arbitrary positive leading single-letter distributions, not only disjoint marker supports.

The algorithm does not preselect an order or brute every alphabet permutation. From actual finite leading supports, for a candidate leading word u, impose a precedence edge from the competing word's first differing symbol to u's symbol, for each other word. These strict inequalities exactly characterize total letter orders realizing u as lex greatest. For candidate (u,v) satisfying the noncancellation condition, union their precedence graphs; an acyclic graph has a topological letter order. This is complete for the declared class of all letter-permutation lex certificates (not all multiplicative monomial orders). If found, leading map x↦max(u x,x v) is strictly increasing on fixed-degree words (both individual maps strictly increase); its coefficient is c_i, −c_j or c_i−c_j depending on the maximum. Sparse descending elimination identifies the unique source monomial by stripping u prefix or v suffix, then subtracts its full cross contribution. Left division is the same single-leading-product algorithm. No alphabet^d matrix materialized in this mode.

If no all-degree lex certificate, finite homogeneous exact linear algebra remains available: enumerate word coefficients at the actual needed degree, build sparse column map X↦q_i X−X q_j, test exact consistency and uniqueness. Resource cap checks a conservative upper on dense cells and returns unresolved (no silently allocated exponential matrix by default); rank-deficient solution gives ambiguous-grade status, no full-nonidentifiability claim. A complete finite recovery via this exact fallback may still be uniquely valid although the all-degree cheap certificate failed. The alphabet for a complete positive finite law can be inferred from observed bytes, since every positive source coefficient appears with positive mass in P1; arbitrary signed kernel tests instead explicitly use declared alphabet. Complexity includes actual leading-support precedence prep, polynomial product/support growth, exact matrix operations/rational bit complexity, whole raw coefficients and code building. Named work units not hard RAM/time. Direct exact raw two-law provider is a valid fallback.

## Constructed paired-exposure verification / reusable checkpoint

New constructed finite matched population, two latent types and variable prefix/body lengths1..3, both prefix and body use the same binary raw alphabet and overlapping spellings (no semantic delimiter). Compiler receives only complete P1,P2. Observable min degrees2,3 determine δ=ell=1; type rank2 recovered. Every latent prefix/type and body coefficient recovered exactly up to permutation, full noncancellation certificate. Seen raw supports29 and109 distinct strings; 7 and37 raw strings admit multiple positive onset lengths. Thus no annotated segmentation oracle. Exact further projection from raw horizons3,4, resource fallback, nonunit ell2 control, and cyclic intertwiner ambiguity control.

MV1 wraps one LON1 learned latent prefix/type distribution and body source library; external repeat count drives arbitrary positive r after decoding. Direct control uses same wrapper and shared raw dictionary/integer-ticket codec for the two complete observed regimes, fully appropriate for seen-law cost. Actual full joint checkpoint106B vs direct640B; all complete and reachable prefix probabilities in seen regimes exact identical. Both unknown prefix and body weights and library code charged. **Prospective constructed r3 control generated separately after recovery:** 412 complete possible raw words, every complete/prefix event correct by the recovered operator. Direct table has no r3 row; its code comparison is among observed regimes, not matched-quality future productivity. Under stated architectural assumptions, arbitrary r law uniquely follows by exact identification, not merely the tested r3. This is a constructed structural transfer proof and demonstration, not evidence of natural language model quality.

Other algebra tests: q1=ab,q2=ba and a1=x,a2=y, degree1 cross intertwiner Z=a. Set X1=xa,X2=−xa,Y1=aba−aab,Y2=0; both signed residuals identically zero. Exact finite solver reports ambiguous grade, a proper constructed model using these leading bodies triggers honest direct fallback145B. This is not two full equal positive probability laws. Separate non-unit-body ell3 fixture where each leading support has identical extremes aaa,bbb with equal weights but differing middle word (aab vs abb): no letter-permutation lex cert; exact finite degree1 dense fallback nevertheless uniquely recovers A,Q, with 56 named bounded dense cells across cross solves, and no-cap default unresolved. This checks the distinction between failure of cheap certificate and true grade ambiguity.

Main 1,267 assertions, 0.01994 seconds exact constructed fit, 0.37406 seconds all main checks, 50,428 KiB max process RSS, 980 named work units. Three separate targeted dense fallback assertions. No GPU speed claim. These are population rational inputs, no samples taken. A finite known common ticket grid could recover both exact raw laws under the earlier conservative rounding theorem (P2 denominator divides D_A D_Q²), but sample/stability cost is not solved here, nor inferred from this fixture. Even known-body latent onset has a prior all-input inverse nonuniformity counterexample; joint learning does not magically remove it. No new FIT or reserve data.

## Scientific boundary and next useful work

The full construction now provides a principled architecture path: when actual raw observations contain matched repeat-operation variation rather than an imposed hidden grammar, prefix and reusable body types can be learned jointly without internal segmentation, with exact structural extrapolation and paid code. The conditions are nontrivial and testable at population level, but realistic finite data, learned onset/exposure observation and other operation families remain unresolved. The single-context positive gauge and cyclic grade intertwiner obstruction delimit where this method cannot certify. Do not spend on neighboring synthetic family variants or claim universal language ability; seek actual evidence for observable matched-operation variation or a different major approach.
