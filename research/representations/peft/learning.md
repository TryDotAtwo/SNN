# Training discrete changes without a straight-through estimator

Fix the decoder's input features $X$ on the training set and the current softmax $p_{ij}$ of token $j$ in position $i$. An action on output $j$ changes its logit by $u_{ij}$, with the zero action always present. It may implement a sparse edit, a simultaneous threshold crossing, a new scale, a quantized column or a low-rank proposal. It must include the effect of its final encoding. Write $y_{ij}$ for one-hot or soft targets with unit row sums.

## Exact majorization and its limitation

The change in summed negative log likelihood is at most

$$
\sum_j C_j(u_j),\qquad
C_j(u)=\sum_i [p_{ij}\operatorname{expm1}(u_i)-y_{ij}u_i].
$$

For each example set $z_i=\sum_j p_{ij}\exp(u_{ij})$. The difference between bound and truth is **exactly** $\sum_i(z_i-1-\log z_i)\ge0$. This is the tangent inequality for the log partition, related to [the Poisson trick](https://arxiv.org/pdf/1707.08538#page=3). Even simultaneous accepted edits with nonpositive total cost cannot increase the training loss in exact arithmetic. A predicted gain is a lower bound on training gain, not on validation gain. A common logit shift can create slack despite leaving the softmax unchanged. Refreshing $p$ permits another round. One can use any finite proposal set at each round. A proposed change to the hidden features of an earlier layer does not in general separate across final columns.

**Bias profiling.** Let $e_j=\sum_i p_{ij}$, $n_j=\sum_i y_{ij}$, $M_j(u)=\sum_i p_{ij}e^{u_i}$. For $n_j>0$ the minimizing constant added to $u$ is $\log(n_j/M_j(u))$. Comparing with the best bias alone gives the incremental cost

$$
 n_j\log(M_j(u)/e_j)-\sum_i y_{ij}u_i.
$$

This is the conditional log-loss difference for locating positions of this token. It excludes mere changes in marginal exposure. It also holds for comparing **any** fixed marginal multiplier $b_j>0$ against that same multiplier with a shape change and bias $\log b_j-\log(M_j(u)/e_j)$. For zero count, use a finite smoothed intercept and no shape. An optional empirical Bayes working model takes $n_j\mid b_j\sim{\rm Poisson}(e_j b_j)$ with independent $\operatorname{Gamma}(\alpha,\alpha)$ multipliers of mean one. Then $\mathbb E[(n_j-e_j)^2-n_j]=e_j^2/\alpha$ and the posterior mean is $(n_j+\alpha)/(e_j+\alpha)$. This yields a moment estimator with a no-variation boundary if the pooled excess is nonpositive. It interpolates between unity and the unsmoothed optimum, hence cannot increase the intercept-only bound. Dependent tokens, model misspecification and selection across many candidates can hurt transfer. Evaluate actual held-out examples.

## Spending a budget

For each output and each cost vector retain nondominated pairs (resources, cost). Combine outputs by min-plus convolution, discarding a state only when another uses no more of every resource and has at most its cost. This is exact for additive discrete resources and independent actions. In the common case of a fixed-width slot with one optional action per column, choose the best improvement per column and retain the largest positive gains that fit, by exchange. A pure allocation and an empty allocation are legal. Charge a shared dictionary once, including any basis learned from the task. When joint actions occupy the same column, evaluate the exponential of their sum. Summing separately measured gains is invalid. Enforcing a global rank or a shared table couples actions. In that case the rule is conditional on the chosen dictionary or factor. Peak allocations and latency of fused kernels are not additive, and belong in a separate execution comparison.

For a matrix $U$ of logit changes from a shared library, sufficient statistics are $P^\top\operatorname{expm1}(U)$ and $Y^\top U$. Accumulate a vocabulary tile at a time, reducing the winning candidate before moving to the next tile. With hard labels $Y$ is an index array. For a column-specific gate only one extra score per column is needed. No per-weight optimizer moments or gradient through the backbone are required. Reading each activation and log normalizer again still costs time. The competing head-only LoRA can use exactly the same frozen-prefix cache. Caching is unavailable for a trainable prefix.

## More than two outcomes per transfer

In grid units with $P=I$, suppose $W$ is already an integer point, $U_0=W-\Phi$, $V_0=\Phi$. Use grids of step 1 and 2. At a transfer of $3/4$, phases $-3/8,0,3/8$ give increments $-1,+1,0$ respectively, all with margin at least $1/8$. At zero transfer all synthesize $W$ after rounding. To realize both a zero and a negative increment by a common positive pulse $t$ in the first period, under initial fine margin $\mu$, the effective displacement $t-\Phi$ must reach $1+\mu$ and also be able to stay below $1/2-\mu$. As $|\Phi|\le1/2-\mu$, this requires $1/2+2\mu\le t\le1-2\mu$, giving $\mu\le1/8$ in this regime. The displayed choice attains the bound. This implements a ternary field with a rank-one column gate. The field must be reproducible from already shared data or counted in full. An arbitrary task-trained field hidden in the initial lift is not a parameter-efficient method.
