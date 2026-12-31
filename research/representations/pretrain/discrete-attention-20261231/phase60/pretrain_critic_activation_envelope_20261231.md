# Universal semantic activation-mass and resource envelope

Source-only independent result, 31 Dec 2026. Motivation: a learned latent raw parser can put little posterior mass on the event that makes a semantic operation available. A more accurate downstream solver cannot recover that mass without changing the actual proper generative law. This is a basic concave resource-allocation argument, not a claimed novel general optimizer or model performance result.

## 1. Bound independent of downstream semantic operation

For fixed observed input x_i and target event y_i of multiplicity m_i, suppose a proper output law is
P_i = (1-t_i) Q_i + t_i R_i,
where Q_i is the fixed proper fallback, 0<=t_i<=1 is the activation probability determined by input/state, and R_i is any proper semantic provider, including one with arbitrary reasoning architecture. Let p_i=Q_i(y_i)>0 and alpha_i=(1-p_i)/p_i>=0. Necessarily
log(P_i(y_i)/p_i) <= log(1+alpha_i t_i).
Hence the whole raw log gain is at most the sum over i weighted by m_i. This upper allows an ORACLE provider assigning probability one to the target on every activated example, so no proof-search quality or architecture assumption is needed. It can be attained as a relaxation with distinct input contexts and target-perfect provider; arbitrary conflicting labels on identical observable inputs need not attain it.

If fallback rows are themselves learned but tied by declared source-only features, use their exact affine mixture: P_i(y_i)=sum_r a_{ir} q_r(y_i)+t_i R_i(y_i), a_{ir}>=0, sum_r a_{ir}=1-t_i. Allow unrestricted proper relaxed semantic rows per observable source signature (or independently per example for cheaper upper). This feasible law family is convex; weighted concave log likelihood has exact AM-GM tangent upper from any positive candidate reference v_i: product(P_i(y_i)/v_i)^m_i <= (max_{feasible rows} sum_i m_i P_i(y_i)/v_i / N)^N, N=sum_i m_i. Linear support factorizes over independent tied fallback/semantic row menus. A positive support-maximizing concave reference gives equality in that relaxation, not necessarily in the discrete physical model. This handles context-varying proper fallback, zero semantic support, and raw label multiplicities; no fake confidence.

Within repeated identical input groups with fixed t and common fallback, an exact sharper unrestricted-semantic maximum is the constrained multinomial MLE: for observed answer counts c_y, final law r_y>= (1-t)q_y and sum r=1, optimum r_y=max((1-t)q_y,c_y/lambda), with lambda chosen from the active constraints (zero counts carry lower bound only). This is the standard waterfill by KKT. It prevents scoring inconsistent answers as independently perfect. For arbitrary non-singleton event masks use the general convex support bound.

## 2. Exact resource allocation envelope

If a declared actual execution samples the activation and each activation costs at least known c_i>=0 (with m_i weights), expected added cost is at least sum m_i c_i t_i. For total allowed expected budget C, relax input-only gate constraints and let the gate itself know the target. The maximal possible raw gain in natural logs is then bounded by

G(C)=max_{0<=t_i<=1, sum m_i c_i t_i<=C} sum m_i ln(1+alpha_i t_i).

This is an ordinary separable concave allocation. Remove zero multiplicity, set t=1 on free positive-benefit c=0, and t=0 for alpha=0 when cost positive. If budget pays every positive-benefit active coordinate, use t=1. Otherwise a common positive Lagrange multiplier lambda gives

t_i = clip(1/(lambda c_i)-1/alpha_i, 0, 1).

Proof: derivative alpha_i/(1+alpha_i t_i) decreases strictly; KKT at interior is derivative=lambda c_i, while at endpoints the corresponding one-sided inequality holds. Multiplicity cancels. Concavity proves global optimum. For rational alpha,c,C, obtain exact rational allocation without numerical solve: set u=1/lambda, sort the rational activation breakpoints c/alpha and saturation breakpoints c(1+1/alpha), sweep cost as a continuous piecewise affine increasing function of u. Interpolate linearly in the interval containing C; any plateau yields the same solution value. O(N log N) comparisons plus rational arithmetic, no claim of constant limb complexity. Directed logarithm intervals then certify G(C)/ln 2 above or below a declared bit gain. The inverse minimum necessary expected activation budget for prescribed log gain follows monotonicity; log roots may be irrational, so return a certified interval, not fabricated exact rational.

Any actual architecture with the declared activation-cost lower bound and prescribed quality/code contract is ruled out if this oracle envelope cannot meet the required raw gain, even though the oracle provider may be unrealizable. Fixed preparation, model bytes, memory, exchange and other costs are separate resource constraints. Do not multiply incomparable units without an explicit user's objective.

For stochastic sampled correct-answer utility rather than log loss, improvement is at most sum m_i t_i(1-p_i), giving the ordinary fractional-knapsack envelope under the same activation budget. Deterministic MAP accuracy is different: a tiny change can break an old tie, so activation mass alone does not bound MAP accuracy improvement; use per-input margin/TV certificates instead.

## 3. Limits relevant to the current project

An exact analytic marginalizer may evaluate all branches regardless of their posterior probabilities. The expected activation-cost statement applies only to a real sampled branch execution, or another explicitly proved resource lower contract; not a CPU/GPU lower bound for Green matrices or dynamic programming. The statistical log-gain bound still applies to the law independent of execution route.

If t_i is a fixed posterior event of a frozen upstream model, evaluate the direct envelope or tied fallback relaxation; do not optimize t for free. Changing segmentation/mark eligibility changes the joint law or is an unobservable latent reparameterization, and must be charged/retested under the actual joint score. A provider deliberately renormalized on a rare event is a different proper model from a provider with explicit fallback; one may not equate those predictions.

This is an exact broad useful exclusion criterion before spending scarce resources on downstream operation learning, not evidence that all reasoning architectures or all raw languages are impossible. No data or actual panel scores are used in this note.

