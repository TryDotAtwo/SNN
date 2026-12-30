# When a high-rank change helps next-token prediction

Assume a frozen feature map and linear output head. We compare infima of **population cross-entropy**, without a learning-rate assumption. The lower bounds allow unbounded predictions. Changing the feature map, giving the competitor other input information or changing the base requires a new comparison.

## 1. From contrast errors to risk

Let $x$ be a column of $d$ features, $\Sigma=\mathbb E xx^\top$, $p=\operatorname{softmax}(W_*^\top x)$ the label law on $m\ge2$ tokens, and $q$ the prediction from a candidate $W$. Subtract the mean column of $W_*$ without changing the law. Assume

$$
\mathbb E e^{\pm x^\top w_{*j}}\le M,\qquad
\mathbb E(x^\top v)^4\le\kappa (v^\top\Sigma v)^2
$$

for all $j,v$. Write $\|v\|_\Sigma^2=v^\top\Sigma v$, $D=W-W_*$, and $R(W)=\mathbb E{\rm KL}(p\|q)$ in nats. For a constant depending only on $M,\kappa$,

$$
 R(W)\ \ge\ \frac{c}{m(m-1)}\sum_{i<j}
 \min\{1,\|D_i-D_j\|_\Sigma^2\}. \tag{1}
$$

**Proof.** After drawing a label, choose one of its $m-1$ partners uniformly. Return the unordered pair and the original label. The KL chain rule, dropping the divergence of the pair marginal, gives a lower bound by the sum of logistic divergences with coefficients $(p_i+p_j)/(m-1)$. For a pair let $Y=x^\top(D_i-D_j)$ and $v^2=\mathbb E Y^2>0$. Paley–Zygmund gives $\Pr(|Y|\ge v/\sqrt2)\ge u=1/(4\kappa)$. Put $a=\log(12M/u)$. Except with probability at most $5Me^{-a}<u/2$, both true logits have magnitude at most $a$ and the full softmax denominator is at most $m e^a$, by Markov and the union bound. No independence is required. On the intersection $p_i+p_j\ge 2e^{-2a}/m$. Bernoulli divergence from true logit $z$ to $z+Y$ is the Bregman divergence of $\log(1+e^z)$. It grows along each ray. On the first unit of either ray the second derivative is at least $h=e^{2a+1}/(1+e^{2a+1})^2$. Hence divergence is at least $h\min(1,v^2)/4$. This gives (1) with $c=u e^{-2a}h/4$. Zero variance needs no argument.

For the reverse direction center $D$ by subtracting its mean column and denote the result by $D^c$. If $M'=\max_j\mathbb E\exp(2x^\top w_{*j}+2|x^\top D^c_j|)<\infty$, then

$$
 R(W)\ \le\ \frac{\sqrt{\kappa M'}}{2m}\|\Sigma^{1/2}D^c\|_F^2. \tag{2}
$$

Indeed, for $\delta_j=x^\top D^c_j$, use $\log\sum p_j e^{\delta_j}\le\sum p_j(e^{\delta_j}-1)$, $e^t-1-t\le t^2 e^{|t|}/2$, and $p_j\le e^{x^\top w_{*j}}/m$ by centering and Jensen. Apply Cauchy–Schwarz to each term. The constants in these proofs are conservative. The result transfers a separation in approximation error to a separation in prediction, without forecasting a number for a checkpoint.

## 2. The relevant spectrum for LoRA

Write $\Pi=I-\mathbf1\mathbf1^\top/m$, $T=\Sigma^{1/2}(W_*-W_0)\Pi$ and $L=\max_j\|T_j\|_2$. For any additive adapter of rank at most $r$,

$$
 \inf_{\mathrm{rank}(B)\le r} R(W_0+B)\ \ge\
 \frac{c\sum_{\ell>r}\sigma_\ell(T)^2}{(m-1)\max(1,4L^2)}. \tag{3}
$$

Project each contrast in (1) perpendicular to the column space of $\Sigma^{1/2}B$. This removes $B$ and leaves differences between projected columns of $T$, of length at most $2L$. The sum of squared pairwise distances of centered columns is $m$ times their squared Frobenius norm. Apply the best rank-$r$ approximation bound. Conversely project $T$ onto its leading left singular space and lift the projection through the pseudoinverse of $\Sigma^{1/2}$. This is a rank-at-most-$r$ update. Equation (2) bounds its risk by the same tail times $\sqrt{\kappa M'}/(2m)$. For Gaussian features with bounded target and displacement column norms in the $\Sigma$ metric, both moment constants are bounded independently of width, including for this projection. The theorem applies separately to each floating or frozen quantized base $W_0$.

**Consequence without a stored sign pattern.** For $n=2^r$ let the $n$ rows of $A$ enumerate the binary vectors of length $r$ and $B=A^\top$. Then $AB\bmod2=(\mathbf1\mathbf1^\top-H_n)/2$ for the Walsh matrix $H_n$. Take $P=I$ and the positive phase in [the modular construction](kernel.md), with grid step $s$, base weights on the grid in a bounded range with room for one increment, and $x\sim N(0,I/n)$. The target adds $s(AB\bmod2)$. The kernel hits it exactly. All $n-1$ nonzero singular values of $T$ equal $s/2$. Any real additive rank $o(n)$ leaves a positive asymptotic cross-entropy gap for fixed $s>0$. This illustrates (3). Its premises concern the **centered, activation-weighted** spectrum. A high-rank weight invisible on the features contributes nothing.

## 3. A separation even from a monotone quantizer with a low-rank shift

Here the competing quantizer may have trainable thresholds and trainable reconstruction values, so a spectral argument on its output would be inadequate.

Let the base consist of unsigned $K$-level integer codes $q^0_{ij}=2a_{ij}+b_{ij}$, with $K$ even and $b_{ij}\in\{0,1\}$. Use a common step $s>0$ and a common fixed origin. Fix any nonempty set $J$ of $t$ switched outputs. The target keeps other columns unchanged and flips the low bit in each column in $J$. By the [kernel identity](kernel.md) this costs one fixed all-ones factor and $m$ binary switches. No task-dependent phase needs to be transmitted. Define $H_{ij}=1-2b_{ij}$ on the active columns.

Compare with either a real additive rank-$r$ update, or a single scalar quantizer per column applied to $u_{ij}+L_{ij}$ where $\mathrm{rank}(L)\le r$. The original latent $u$ may contain arbitrary fractions. Its old monotone per-column encoder must assign the stated original codes. At output allow any monotone scalar step function $f_j$ with up to $K'$ levels, in base code units, independently for each column. This includes positive scales and offsets, clipping, and a single low-rank shift within a fixed quantizer. A group-specific encoder requires paying for its additional thresholds. Replacing the old latent by an arbitrary nonmonotone table is outside this comparison.

For fixed high digits $a$, consider binary predictions on the $dt$ active entries of the form

$$
 \operatorname{sign}\left(f_j(c_{j,a_{ij}}+L_{ij})-2a_{ij}-1/2-\beta_i\right), \tag{4}
$$

where $c$ are arbitrary real numbers and $\beta$ arbitrary row offsets. For the floating adapter instead use $\operatorname{sign}(L_{ij}-\beta_i)$. Let $e$ be the least number of disagreements with $H$ in the relevant class. For $x\sim N(0,I/d)$ and uniformly bounded target codes in physical units,

$$
 R(W)\ \ge\ \frac{c\, t\,e}{2d\,m(m-1)}\min\{1,s^2/4\}. \tag{5}
$$

**Proof.** Denote the candidate error in code units by $E=(W-W_*)/s$. Fix a partner column $k\in J$ and let $\beta_i=E_{ik}$. Wherever $|E_{ij}-\beta_i|<1/2$, the candidate's output relative to $2a_{ij}+1/2+\beta_i$ is on the side prescribed by $H_{ij}$. Choose $c_{j,a}$ at the old decision boundary between codes $2a,2a+1$. For an originally even entry, replacing $u$ by $c$ only increases the argument, preserving the required high output. For an originally odd entry it only decreases it, preserving the low output. Thus (4) agrees on all those entries. For a floating update the same conclusion follows directly from $E_{ij}=L_{ij}-H_{ij}$ in code units. At least $e$ entries have error difference at least $1/2$ for each $k$. The capped squared contrast in (1) for $j,k$ is at least the fraction of such rows times $\min(1,s^2/4)$. Sum over partners, removing double counting. This proves (5). If a competitor can overwrite $h$ arbitrary cells after producing the matrix, replace $e$ by $(e-h)_+$, by ignoring those cells in the prediction argument.

**Non-vacuity and scope.** Conditional on arbitrary high digits, take independent fair low bits, before picking an adaptation task. For (4) there are at most

$$
 p=r(d+t)+t(K/2+2K'-1)+d
$$

real parameters and $N=(2K'-1)dt$ polynomial comparisons of degree at most two. Compare the latent with each breakpoint, then each output value with the required cut. Ties at a breakpoint can be resolved by an infinitesimal movement toward the specified adjacent interval on this finite set of inputs. A row offset can be perturbed without changing the strict successes. This assumes ordinary monotone quantizers whose breakpoints belong to adjacent cells. For floating updates drop the threshold and codebook parameters and use $N=dt$. For $N>p>2$, [Warren's sign bound, Theorem 2](https://home.ttic.edu/~nati/Publications/SrebroAlonJaakkolaNIPS04.pdf#page=4) and a union of Hamming balls give, for $0<\epsilon<1/2$,

$$
 \Pr\{e\le\epsilon dt\}\ \le\ (8e_{\rm Euler}N/p)^p 2^{-dt(1-h_2(\epsilon))}.
$$

For fixed alphabet sizes and $r=o(\min(d,m))$, $t\ge\gamma m$ for any fixed $\gamma>0$, this is exponentially small in $dm$. Even a union over $2^m$ possible active sets preserves the result as both dimensions grow. Thus there exist bases working simultaneously for a whole family of tasks at a nonvanishing NLL gap. The result also covers $o(dm)$ sparse exceptions. The fixed-grid sparse alternatives in the identity basis alone are particular cases.

This is an **approximation separation**. Nothing establishes that natural domain changes are low-bit swaps or that switches can always be found cheaply. A direct bit editor, or a nonmonotone lookup table per column, can implement the same tasks. No lower bound is claimed against those alternatives. If the correct shift is itself real low rank, a floating adapter can have zero risk while every retained fixed-grid code misses the needed contrasts. If $s$ tends to zero the claimed constant separation need not persist.
