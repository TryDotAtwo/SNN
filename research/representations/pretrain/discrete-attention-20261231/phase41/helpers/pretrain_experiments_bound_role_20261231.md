# Correlated operand binding versus independent role mixture

## General representation obstruction

Condition on causal input, with finite operand labels. Let desired joint pair law be P, and Q a mixture of K product-role distributions:
Q(i,j)=sum_k w_k a_k(i)b_k(j), w_k>=0, sum w=1, each a,b normalized. This is the usual nonnegative rank model (Wyner common information and approximate nonnegative rank are longstanding, see primary https://eccc.weizmann.ac.il/report/2013/158/ and https://eccc.weizmann.ac.il/report/2013/056/; no priority claim).

Let A(i,j)=sqrt(P(i,j)), s=||A||_2. Bhattacharyya affinity obeys
BC(P,Q)=sum_ij sqrt(P_ij Q_ij)
 <= sum_k sqrt(w_k) (sqrt(a_k))^T A sqrt(b_k)
 <= s sum_k sqrt(w_k) <= s sqrt(K).
The first inequality uses subadditivity of positive square root, second Euclidean unit norms of square-root probability vectors, last Cauchy. Therefore (standard Jensen against sqrt(Q/P)) D(P||Q)>=-2 log BC(P,Q)>=max(0,-log(K s^2)), including infinite divergence when Q=0 on P support. Also TV(P,Q)>=1-BC(P,Q). For r roles replace matrix spectral norm with injective tensor norm over nonnegative unit Euclidean vectors; identical proof, though computing the norm may be hard.

Uniform diagonal target P(i,i)=1/n: s^2=1/n, so K-head mixture pays *at least log(n/K)* excess joint log loss for K<n; TV>=1-sqrt(K/n). The KL bound is attained for K dividing n by K equally weighted components, each independent uniform over a disjoint block of n/K labels. Exactly producing the diagonal requires K>=n (unless an explicit dependent binding), with point masses permitted. In strict positive-ticket RAM1 product heads the off-diagonal leak never vanishes exactly when n>1. With added positive arbitrary background law B at weight beta, replace affinity bound by sqrt(beta) BC(P,B)+sqrt(1-beta)*sqrt(K)*s, clipped at1; strong background can already represent correlation. Do not use native-only bound for such full mix.

This bound applies when the required observable output identifies the joint role tuple (injective coding, or explicitly known jointly separating measurement that actually observes the joint tuple law). Ordinary arithmetic result collisions can collapse the entire obstruction: data processing goes in direction KL(output)<=KL(latent), not reverse. No claim that GSM answer classes identify the actual latent operand relation. No universal model or Transformer lower bound. This motivates an explicit dependent binding representation, not another lexical-mask sweep.

## Exact representation and tied learning

BRM1 adds an explicit canonical partition/grouplist of an operation's role positions. Each group draws one causal operand occurrence with a positive learned dyadic role distribution, then all its positions reuse the same occurrence. It realizes perfect diagonal reuse with a single shared draw, rather than n independent heads. The selected handle needs ceil(log2 n) bits in a sampled execution (posterior or exact marginal state may be larger and must be charged). Typed semantics depending on identity keep occurrence identity in the operand value; equal semantic values may merge only where future consumers really cannot distinguish them.

Group partition is part of physical shape/operation wire, not assumed from target. Ordinary independent roles correspond to singleton groups, exact generic fallback. Compile each bound branch to a deterministic operation on unique group draws, expanding the tuple only at execution; existing exact semantic polynomial profile applies unchanged to all tied parameter occurrences. Normalization over unique group draws, not repeated references. Invalid result explicit base fallback. Whole finite offered architecture menu and actual private wire accepted only on strict exact likelihood/code gain, no global unrestricted AST search or optimization guarantee. Number of latent tuples can drop from n^r to n^g for g distinct draw groups, before semantic quotient; actual enumeration/runtime costs depend on supports, bit widths, and native operation, not a hardware assertion.

Source pretrain_experiments_bound_role_20261231.py dependency contextual_role.py. Exact rational norm upper: form componentwise outward dyadic upper roots U>=sqrt(P); A^T A<=U^T U entrywise, weighted positive-vector Collatz certificate max_i(Cv)_i/v_i upper bounds spectral radius even without convergence; cap by Frobenius bound1 or row/column norm. Precision/iteration only tightens, never permits unsafe exclusion. A rigorous rational upper on exp(-KL) is min(1,K*bound), avoids approximate eigenvalue decision.

Constructed controls 259 (190 diagonal shapes,60 random product mixture affinity numerical sanity checks,9 exact all-use paired-role edit comparisons), exact partition wire/reload and native law; constructed binding case 22 B vs same independent layout26 B, strict exact paid architecture selection. These are mechanism checks, not real reasoning performance. No raw data or new FIT after the closed contextual test.

## Transfer to multiple observable intervention worlds (stronger scope condition)

A family of deterministic output maps that jointly separates individual latent tuples does NOT necessarily identify a *law* when each map is observed marginally in a separate world. E.g. row and column projections distinguish four tuple labels as a pair, yet their separate marginals agree for the perfectly correlated fair diagonal and independent fair uniform. Thus a joint-tuple lower bound cannot be claimed from mere point separation.

Assume instead the same latent joint law P or Q across causally defined source interventions, with declared positive world weights a_j summing to1 and deterministic output maps T_j. Let T stack a_j T_j, mapping latent distributions to the observed law of (world ID, output class). If T has a certified left inverse R, k = ||R||_{1→1}=max column absolute sum, then TV(P,Q)<=k TV(TP,TQ). Therefore sum_j a_j KL(T_jP||T_jQ)=KL(TP||TQ)>=2 TV(TP,TQ)^2 >=2[max(0,1−sqrt(K)s)/k]^2 in nats. This turns the latent product-head obstruction into an observable lower bound only when actual intervention observation law is identifiable and shared-latent premise holds. Exact rational pivot minor + left inverse verifies T injectivity and gives a possibly loose k bound; no claim of optimal conditioning. If rank deficient, no positive result is issued (a restricted/partial target family may still be identifiable). Exact outward sqrt upper gives rational lower on this observed divergence. Source pretrain_experiments_observable_role_rank_20261231.py, 100 exact pushforward-TV controls, marginal counterexample rank3 vs identifying row+col+parity rank4, k<=6, positive observed KL bound. No actual interventions or new data.

Independent critic PASS on BRM1 and prior feature-fiber source/proof, 06:24 UTC.
Independent critic PASS on observable-intervention transfer (same latent law and fixed world weights required; rank deficiency not universal impossibility), 06:25 UTC.
