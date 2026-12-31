# Joint metric selection for one rational power-bounded operation: exact minimum dilation defect rank
2026-12-31. Independent general proof and finite exact algorithm. No data or fitting. Classical discrete Lyapunov/Gramian and Popov–Belevitch–Hautus observability results are the main tools, not claimed novel: M. L. J. Hautus, *Controllability and observability conditions of linear autonomous systems* (1969), [publication](https://research.tue.nl/en/publications/controllability-and-observability-conditions-of-linear-autonomous/); the established minimum number of unrestricted inputs/outputs equals maximum geometric multiplicity, see e.g. [Minimal Inputs/Outputs for a Networked System](https://arxiv.org/abs/1610.00063). The derived quantity is the exact auxiliary dimension of our rational isometric-dilation representation when the positive metric itself can be chosen.

## Theorem
For rational square matrix A, there exists a rational symmetric positive definite G with A^T G A ≼ G iff A is power bounded: all complex eigenvalues have modulus ≤1 and every unit-circle eigenvalue is semisimple.

If feasible, put
  m = max_{λ eigenvalue of A, |λ|<1} dim_C ker(A−λI),
taking m=0 with no strictly stable eigenvalues. Then
  min_{G∈Q, G=G^T≻0, A^T G A≼G} rank(G−A^T G A) = m.
The same minimum holds allowing arbitrary real G. Consequently the optimal auxiliary dimension, within the isometric-dilation interface retaining the original state embedding and learned positive metric, is exactly m. The minimum reflection count of that interface remains rank(A−I) (previous theorem), independently of metric. Minimal defect rank is not necessarily minimal metric wire, condition number, rounding precision, transient arithmetic or elapsed execution.

## Proof
Necessity of the spectral condition follows from ||A^n||_G≤1 for every n; any eigenvalue outside the unit circle or nontrivial Jordan block at unit modulus makes powers unbounded. Conversely assume the spectral condition.

The stable and peripheral subspaces admit a **rational invariant direct-sum decomposition**. Factor the minimal polynomial over Q. If an irreducible factor has a root λ with |λ|=1, its nonzero reciprocal λ^{-1} is also a conjugate root (complex conjugation; ±1 trivial). Its reciprocal polynomial must be a scalar multiple of the same irreducible polynomial, hence all roots occur with their reciprocals. Since all eigenvalues have modulus ≤1, every root of this factor has modulus exactly one. Thus irreducible factors separate strictly stable from peripheral, the products p_s,p_u (with minimal-polynomial powers) are coprime, and ker p_s(A), ker p_u(A) give rational invariant subspaces. Peripheral factors have exponent one by semisimplicity.

On the peripheral block A_u there is a real SPD isometry metric: choose a real similarity making the semisimple spectrum into orthogonal ±1 and planar rotation blocks. The symmetric linear equations A_u^T G_u A_u=G_u have rational coefficients. Their real solution space is the real span of a rational nullspace basis; positive definiteness is open in this space. Consequently there exists an exact rational SPD solution G_u.

On the stable block B=A_s (dimension n), for any SPD metric with slack D_s=G_s−B^T G_s B≽0, factor D_s=C^* C over reals, with rank C=rank D_s (a rational factor C^T H C also suffices). Iteration and B^k→0 give the convergent identity
  G_s = sum_{j≥0} (B^T)^j D_s B^j.
Therefore its quadratic form is positive definite iff there is no nonzero x∈C^n such that C B^j x=0 for all j≥0. By Cayley–Hamilton, it suffices j=0,...,n−1. This common kernel is B-invariant; if nonzero it contains a complex eigenvector. Hence observability iff C injects on each complex eigenspace. This is the PBH criterion, here proved directly. It forces rank C≥m.

Conversely an m×n rational C injecting on all eigenspaces exists. For each eigenspace choose basis and one maximal minor of its image under symbolic C that is not the zero polynomial (some complex C is injective there). The product of finitely many such minors is a nonzero polynomial of total degree ≤sum of geometric multiplicities≤n. A polynomial over C of degree at most n in each variable cannot vanish identically on the grid {0,...,n}^{m n} (iterated univariate interpolation). Thus a simultaneous injective observer can even have integer entries in [0,n]. Exact observability follows and rank C=m, since some eigenspace has dimension m. Solve the discrete Lyapunov equation
  G_s−B^T G_s B=C^T C.
Its linear operator is invertible (eigenvalues of G↦B^T G B are pairwise products of B eigenvalues, all modulus<1). The unique symmetric solution is rational and, by the series and observability proof, SPD. Its slack rank is m.

Assemble block metric diag(G_s,G_u) and transform back by the rational change of basis, giving the asserted rational upper. For any real or rational feasible full metric, restricting to stable block forces slack rank at least m by the preceding lower argument. In fact peripheral eigenvectors have zero PSD slack (||A x||_G=||x||_G on each eigenvector and semisimplicity spans the peripheral subspace); hence the two subspaces are G-orthogonal as well: for peripheral x and stable y, slack identity gives <x,y>_G=<A^k x,A^k y>_G→0. So no mixed cross term can produce a smaller stable defect. This completes equality over both metrics.

## Exact finite construction algorithm
1. Factor characteristic/minimal polynomials over Q. Exact real-algebraic root isolation/comparison of |λ|² with1 decides stability; reject any outside root or repeated minimal-polynomial peripheral factor. No numerical tolerance needed.
2. Compute rational bases of ker p_s(A), ker p_u(A), giving rational block diagonal form. Omit empty blocks.
3. Solve symmetric linear equations for peripheral invariant metric. Enumerate rational coefficients in its nullspace basis and verify exact SPD by principal-pivot elimination. Guaranteed to find one by openness; no claimed efficient worst-case search.
4. Stable m can be obtained via exact algebraic eigenspace ranks (or rational invariant factors). Enumerate integer m×n matrices C with entries 0,...,n, checking rank n of the stacked observability matrix [C; C B; ...; C B^{n−1}] by rational elimination; guaranteed to find one. This finite grid is a completeness bound, not an endorsement of brute force; rational canonical form or any faster certified observer construction may replace it.
5. Solve rational Lyapunov linear system exactly and verify G_s SPD, slack=C^T C. Assemble full G and verify A^T G A≼G and slack rank=m. Supply G and slack Gram to the already audited rational contraction dilation compiler. All matrix coefficient bit lengths, prep cost and resulting metric conditioning are actual deployment/training costs.

If the search or arithmetic exceeds the declared resource budget, return unresolved and use another valid metric/direct exact path rather than claiming no feasible metric. Spectral rejection is exact exclusion.

## Single vs common metric
This theorem is for one prescribed linear operation. It does NOT imply jointly minimizing individual slack ranks under a shared metric for several operations, or guarantee a common metric merely because every operation separately power bounded. For example A1=[[0,2],[0,0]], A2=[[0,0],[2,0]] are nilpotent and each has a feasible rational metric by the theorem, but A1 A2 has eigenvalue4; a common G would make every switched product nonexpansive, impossible. Shared-metric synthesis remains a joint LMI/rank/resource problem; a common certified candidate or exact fallback is required. Common affine centers and positive raw readout/STOP margins are separate SHN1 architecture conditions. No low-bit parameter or natural-language quality/throughput claim.
