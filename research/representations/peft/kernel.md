# What the synthesis kernel buys

Use $XW$, two streams of shapes $d\times m$ and $k\times m$, and $P\in\mathbb R^{d\times k}$. All algebra before rounding is exact. Write $F(U,V)=U+PV$. Let $C_i(q)$ include exactly the preimage of the stored code, including the declared tie and saturation rules. Below, $q$ can also denote its decoded value if unambiguous.

## 1. Reach and the failure of the identity surrogate

For fixed $S_1,S_2$, write $L=U_0+S_1$, $R=V_0+S_2$. Codes $q_1,q_2$ are reachable by the proposed rank-$r$ transfer if and only if

$$
\{Z:\ L+PZ\in C_1(q_1),\ R-Z\in C_2(q_2)\}\ \cap\ \{Z:\operatorname{rank}Z\le r\}\ne\varnothing.
$$

This follows by real rank factorization. Without the rank restriction the condition is exactly $L+PR\in C_1(q_1)+P C_2(q_2)$, since every representation of that sum determines a transfer. For uniform grids away from overload this describes translates of the image of a box. It does not imply cheap access to these codes. In particular, a dense free initial lift can hide as much task information as the weights themselves.

Put $G=\nabla_{\widehat W}\mathcal L$ and let $J_i$ denote a chosen quantizer surrogate. Holding the grids and basis fixed, the proposed gradient of the transfer is

$$
P^\top J_1^*G-J_2^*(P^\top G).
$$

For identity STE it is identically zero, including after the chain rule through $AB$. The proposed gradients of $S_1,S_2$ are $G,P^\top G$. Different clipping masks or differentiated scales can break the cancellation. Their gradients say nothing by themselves about whether the next discrete code is better. With piecewise constant quantizers the actual derivative vanishes locally off thresholds. Along any affine segment with finite scalar grids the only possible changes are the two sets of threshold crossings. Compute a jump as the full change in the synthesized codes, grouping simultaneous crossings and testing tie values if attainable. This avoids a fictitious descent direction.

A second obstruction holds even for exact optimization. If $Q_i(Y)=Y+E_i(Y)$, the result differs from $W+S_1+PS_2$ only by $E_1+PE_2$. With bounded errors $\|E_i\|_F\le e_i$, two transfers at fixed sparse terms differ by at most $2(e_1+\|P\|_2 e_2)$. In an activation metric multiply by the appropriate operator norms of $X$ and $XP$. Arbitrarily large real factors do not change this fact without leaving the error regime. If both errors have a joint distribution independent of the arguments, the whole loss distribution at fixed sparse terms is invariant under every transfer chosen before that randomness. Independent fresh subtractive uniform dithers on nonoverloading uniform grids are an example, by translation invariance modulo each cell. Unbiasedness alone only fixes the mean weights, not the loss. A fixed shared random draw optimized after observation is outside this statement.

## 2. A lattice calculation that removes both auxiliary matrices

Let $D,E$ be positive diagonal step matrices in the two input spaces. Use a fine nearest grid $D\mathbb Z^d$ and a coarse grid $aE\mathbb Z^k$ with integer $a\ge2$, columnwise. Assume $T=D^{-1}PE$ is integral. It suffices that the **actual** fine translations lie in the fine lattice. Subtract any fixed origins first. Choose

$$
V_0=E\Phi,\qquad U_0=W-PE\Phi,
$$

where $|\Phi_{ij}|<1/2$, and $U_0,W$ round to the same fine code. With no fine ties this is possible for any signs: choose a small enough positive amplitude so $\|T\Phi\|_{\max}$ is less than the minimum fine margin. At an exact tie the sign may be constrained. Take $S_1=DC$, $S_2=aEF$ for sparse integer $C,F$, and $Z=EK$ with integer $K$. Assume no intermediate overload, no ties and no final overflow. Then

$$
\widehat W=Q_D(W)+DC+PE\big[aF+\rho_a(K,\Phi)\big],\quad
\rho_a(K,\Phi)=K+a\,{\rm round}((\Phi-K)/a).
$$

Indeed, $C+TK$ translates the first quantizer by whole steps. Pull $F$ out of the second. Each entry of $\rho_a$ is congruent to $K$ modulo $a$ and nearest to $\Phi$ among those representatives. Thus it is enough to compute $K$ modulo $a$. A large real transfer is unnecessary for the compiled map. Intermediate saturation in a specified physical two-stream format invalidates this simplification unless excluded or treated explicitly.

In particular for $a=2$ and nonzero phases, with $H={\rm sign}(\Phi)$,

$$
\boxed{\ \widehat W=Q_D(W)+D\big[C+T(2F+H\odot (AB\bmod 2))\big]\ },\qquad K=AB.
$$

Here $A,B$ are binary matrices and the transfer in the original formula is $(EA)B$ over the reals. Even counts cancel completely. An odd count selects the nearest odd representative, $+1$ or $-1$. No approximation and no gradient estimator occur in this identity. $P$ can be the identity, a signed permutation, or, for instance, a normalized Hadamard block of size $h$ with $D=sI$, $E=s\sqrt h I$. In the latter case a single coarse move can already be expensive in output norm. Irrational bases generally do not have this lattice property.

**Margin.** For $m_f=\min_{ij}{\rm dist}((D^{-1}W)_{ij},\mathbb Z+1/2)>0$ and $b=\max_i\sum_j|T_{ij}|$, take $\Phi=\eta H$ with $\eta=m_f/(1+b)$ when $b>0$. Fine margins are at least $m_f-b\eta=\eta$ and coarse margins in units of $E$ at least $\eta$. Any separate perturbations smaller than these margins at the two quantizer inputs preserve all codes, independently of the latent rank in exact arithmetic. Large floating factors can violate that margin computationally. The modular path avoids them. For $T=0$ the second branch is irrelevant.

**Finite alphabets.** The fine lattice in the derivation can be virtual. With $K=AB$ and $r$ binary factors, $0\le K_{ij}\le r$ bounds the intermediate guard range for the literal two-stream calculation. The compiled expression needs only the final range and integer accumulation. Reject overflowing moves if exact equivalence is required. Saturation after synthesis instead defines a separate, explicitly clipped decoder. For $T=I$, fixed $b$-bit unsigned packed indices $q$ (a zero point can be subtracted after decoding), and $H=1-2(q\bmod2)$, the final code with $C=F=0$ is exactly

$$
q'=q\ {\rm XOR}\ (AB\bmod2).
$$

It is always a valid $b$-bit code, including both endpoints. At the virtual quantizer the first code can require an extra guard even though the final result fits. For $W$ at a grid point one may take $|\Phi|=1/4$. For a real $W$ with no ties the margin construction gives the very same compiled map. There is no extra stored phase per weight in this example. An arbitrary learned $H$ would cost up to $dm$ more bits and its optimization must be charged.

## 3. What is and is not special to the kernel

- For $T=I$, a fixed integer-grid functional sparse edit in either stream changes only its own support, at most $\|C\|_0+\|F\|_0$ locations. In this case $2F$ is already expressible by $C$. There is no reason to allocate it a quota. A nondiagonal $T$ changes this conclusion.
- For one fixed row mask and free column gates, the kernel gives a signed dense update per selected column. The sign field can be computed from the base digits. A scalar control can therefore make changes of both signs within one column. A single monotone rounding with a constant shift cannot. This claim is sharpened to a task-loss bound in [Risk](risk.md).
- By [binary matrix factorization over GF(2)](https://proceedings.mlr.press/v97/kumar19a.html), a parity mask has a different rank constraint than a real additive matrix. Realizing the mask only requires one AND and parity reduction per pair of packed factors, or XOR of active rectangles. For $r$ factors, storing literal binary entries costs $r(k+m)$ bits before padding. Optimizing floating logits, searching supports or using a table of alternative masks costs more.
- The identical output is available to a direct code editor using the same bit operations. For this family the lift gives an algebraic way to discover and certify the update, **zero intrinsic advantage over that matched editor**. High rank alone and a fixed random sign field are insufficient. Compare directly with [HiRA](https://openreview.net/forum?id=TwJrTz9cRS), [RandLoRA](https://arxiv.org/abs/2502.00987), [ternary multiplicative updates](https://arxiv.org/abs/2608.24469) and [sparse XOR patches](https://github.com/nikshepsvn/bankai). No claim of priority for a mask or bit flip is intended.
- With a fixed public family of $M$ possible updates and independent centered Gaussian gradient noise of variance $\sigma^2$ per element, the expected maximum gain in the linearized objective over **unit** directions is at most $\sigma\sqrt{2\log M}$. Apply the exponential moment bound to the maximum and optimize the positive parameter. Giving a dense field for free after seeing that gradient breaks the hypothesis. A useful family must capture predictable structure or have a data-dependent description whose cost is counted.

The modular expression is one exactly tractable subfamily. It need not maximize the reach of continuous $AB$, preserve independently clipped intermediate formats or work on every quantization codebook. The first section applies to the unrestricted formulation.
