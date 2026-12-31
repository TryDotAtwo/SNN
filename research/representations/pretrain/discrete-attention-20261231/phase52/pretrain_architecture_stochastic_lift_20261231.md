# Stochastic state-changing simulation: exact fibers, reference-law KL, joint architecture/precision

Scope: general finite stochastic native causal modules, different private state spaces, typed public event/effect ABI. Weights-only structural distillation, not retraining or testing on text. No corpus, no GPU. Actual frozen SLM1 checkpoint; no new data opened. All clock/reset and raw alphabet contracts matched.

## 1. General sufficient static nonnegative lift and obstruction

Original nonnegative matrices A_y on private states s, compressed B_y on i, starts alpha,beta and terminal STOP columns f,h. On every typed public context/action, use joint event-and-effect matrices and require a nonnegative lift H with H_{i,s}=0 for incompatible public labels, H1<=1,

 beta H >= c alpha, B_y H >= d H A_y, h >= d_stop H f,

entrywise, c,d,d_stop in [0,1]. Multiplication by nonnegative factors proves beta B_word H >= c d^length alpha A_word. Prefix coverage by H1<=1; complete-string coverage by terminal inequality and d_stop. A public-history-adaptive scheduler sees the same typed trace; enforce at each selected action (context-indexed lifts H_next on left and H_current on right possible). Not a claim about private-state-dependent action choice compared only on raw output.

For fixed B,A,d, maximal c and feasible H are linear inequalities; for fixed H, synthesis of B,maximal d likewise. Joint d H not linear. With disjoint normalized H supports G_j, each compressed event coefficient must cover d M_{i,y,j}, where
 M_{i,y,j}=max_{t in G_j}(H_i A_y)_t/H_j(t).
Add H_i f for STOP. Continuous proper row optimum d_i reciprocal of sum M+STOP, capped at1. For overlapping H each event LP min 1^T b subject b>=0,bH>=r; dual max r^T l subject l>=0,Hl<=1. Independent minimum event masses determine optimum d given H. Exact primal/dual checker and complete small vertex oracle under combinatorial basis cap; otherwise unresolved. No global H synthesis or cheap general LP claim.

For log-integer row weights p_j=2^q_j/sum 2^q, q_j in [0,L], maximize min p_j/M_j by enumerating r=2^k/M_j for positive M_j and k=0..L. Minimal admissible q meeting 2^q_j>=r M_j minimizes denominator at fixed r. Every optimum's minimum unnormalized ratio is an enumerated breakpoint. Zeros in envelope use smallest exponent. Exact within declared row representation.

Static H is incomplete even for exact raw equivalence: two fine states emit same fair binary byte; event0 resets every fine state to0, event1 resets every state to1. One-state fair binary emitter same raw law. At d=1 and stochastic H (or c=1 forces mass1), entrywise inequality plus equal masses forces H equal both distinct point masses. Impossible.

General undecidability even for a.s. stopped finite rational sources: take rational PFA acceptance p(w)=alpha M_w f, strict cutpoint lambda. Original generates iid uniform w with geometric termination, updates PFA state, then emits flag a with probability p(w) or flag r with probability1-p(w), then STOP. Comparison same prefix and flag a with q=lambda/2. If L(w)>0 is common prefix-and-length probability, flag a dominance Q>=P/2 iff p(w)<=lambda for every w; flag r automatically covered because 1-q>=1/2. Both proper; prefix version equivalent by summing complete strings and using terminal flag prefixes. Strict PFA emptiness is undecidable at fixed rational lambda (Rote2025 Theorem1 lambda1/7), so no universal decision procedure for unrestricted all-length fixed-c dominance. Not bounded-horizon or full positive support on all raw strings.

Primary sources: Quantitative simulations by matrices, Information and Computation252(2017),110–137, DOI10.1016/j.ic.2016.03.007, https://doi.org/10.1016/j.ic.2016.03.007 (standard matrix simulation soundness); G. Rote, Probabilistic Finite Automaton Emptiness Is Undecidable for a Fixed Automaton, MFCS2025 section1.1/Theorem1, https://drops.dagstuhl.de/storage/00lipics/lipics-vol345-mfcs2025/html/LIPIcs.MFCS.2025.86/LIPIcs.MFCS.2025.86.html (strict cutpoint). No novelty claimed for standard aggregation, log-sum or transport identities.

## 2. General causal projection and path-ratio/expected KL certificate

Deterministic map g need not be a stochastic congruence. For original proper typed kernel A and coarse B, let a_{s,y,j}=sum_{t:g(t)=j} A_y(s,t). Define comparison extension to fine states
 C_y(s,t)=B_y(g(s),g(t)) A_y(s,t)/a_{s,y,g(t)}
on positive fibers; arbitrary law on nonempty target fiber when denominator0. Initial extension beta_g alpha_s/alpha_G (arbitrary on zero group). STOP probability Bstop(g(s)). C projects exactly B because sums per event and target fiber equal B independent of fine state. Comparison may have extra paths. Original-positive-path ratio factors initial beta_j/alpha_G, each B_y(i,j)/a_{s,y,j}, and STOP analog. Therefore Q(w)>=P(w) E_P[product ratios | public w]. Jensen and log-sum give
 D(P_raw||Q_raw)<=D(alpha^g||beta)+sum_s E_visits(s) D(A(s;y,G,STOP)||B(g(s);y,G,STOP)).
For adaptive contexts use actual context/state occupancy; for infinite horizon require well-defined nonnegative sum/integrability. Zero comparison on positive original fiber gives infinite KL. Exact strong lumpability with matched initial group mass gives exact raw law, but not necessary. This proof requires no fixed H and arbitrary future typed actions when all event/effect labels and compatibility included.

Composition over factor phases: SLM1 emits x from E_s, chooses hidden o from G_x, then transitions T_o(s,t). Include o as auxiliary event and marginalize. D-byte reference-law upper:
 KL(pi^g||pi') + sum_s w_s [ KL(E_s||E'_{g(s)}) + sum_x E_s(x) KL(G_x||G'_x)
 + sum_o (sum_x E_s(x)G_x(o)) KL(T_o^g(s)||T'_o(g(s))) ].
w_s exact expected pre-emission visits under original generator, NOT data frequencies. For fixed groups continuous best rows are normalized aggregate expected flux. Finite low-bit log-integer rows proposed by all decrement breakpoints (floating ranking only); every final model separately exact certified. Worst all-word ratio also follows via initial and minimum per-phase ratio, much weaker than expected guarantee.

## 3. Arbitrary causal joint extension and adaptive coupling

Form joint state (s,i), matching public type. At current pair choose k_{y,t,j}>=0, sum_j k=A_y(s,t). Fine original law unchanged. Define comparison joint process using B_y(i,j) and conditional t distribution proportional to k_{y,t,j}; if sum_t k=0, arbitrary legal fine target (requires nonempty compatible fiber, else reject). Initial analogous. Both projections preserve their stipulated laws. Matching conditional t is optimal for each k by chain rule. Immediate extended joint KL is KL(m(y,j)||B_y(i,j)), m=sum_t k. With future V(t,j), convex local Bellman problem
 min_{k>=0,sum_j k=A} [KL(m||B)+sum_{y,t,j} k V(t,j)].
Terminal STOP included with no future. Finite-horizon recursion exactly minimizes causal-extension KL over such joint Markov policies, not unrestricted raw KL. Conditional history cannot improve finite-horizon Markov value; other comparison t-conditionals only add nonnegative KL. Typed rows must preserve joint actual event/effect labels; comparison of only raw emitted bytes does not certify a private-effect interface.

Implementation evaluates a two-policy menu after op o: deterministic g(t) with transition KL, or maximal coupling of true coarse target distribution p and comparison q=T'_o(i,.) with zero transition KL. Shared diagonal a_j=min(p_j,q_j), residual product (p-a)(q-a)^T/(1-sum a); allocate fine t conditionally within g(t). Maximal group agreement not minimum future cost. Select separately for each current pair, op and remaining horizon. Initial same two choices. Actual SLM1 one public state block; arbitrary typed case restrict target pairs. Exact factorized group-conditional mean V plus diagonal and residual contractions avoids full dense pair transitions. Outward binary fixed-point coefficient/value intervals; rational intervals of correctly rounded Decimal logs; nonnegative expectations and min preserve bounds. Explicit signed-64 dot overflow guards. Precision chosen from finite horizon/local loss bound and accumulator width; cap failure ordinary certificate/fallback. This is a finite two-action menu, not full convex transport solver.

## 4. Actual weights-only evidence

Frozen trained SLM1 raw checkpoint 8553 B, SHA256 de61cd6c051ed784ef95395c9315cb340ddd841e6f25e148b684c30cdf528c37, local /tmp/asta_latent.Om1PpGui/latent.bin. 23 latent states, 23 shared ops, 101 explicit bytes plus one uniform OOV category, external DOC256 reset. No train/test/demo text. Factor source proper at fixed raw framing, not unbounded STOP. No semantic claim.

Exact rank lower: two-category joint matrix factors via rows alpha diag(E_x) A_x, A_x=sum_o G_x(o)T_o, and columns E_y. Any m-state finite linear hidden realization at that split has rank<=m, including time-dependent rows with same split. Exact modular rational witness p=65521, 23x23 determinant=26182 modulo p, all row denominators invertible. Row/col categories in JSON. Thus every exact finite linear hidden realization needs >=23 states, regardless arithmetic representation, not lower bound arbitrary nonlinear recurrent bits or approximate realization.

Compiler: one full greedy dendrogram, 2024 pair-merge evaluations at continuous reference-flow optimum. For each state count full 1..4 log-exponent-width menu E,T,pi, keeping G original 4-bit, 1472 candidates. Every candidate actually serialized and zlib level9 compressed (strong common lossless comparator). Dense SLM1 or explicit widths SLG1 wire full alphabet/dims, no group/H needed during decode. Exact original fallback. Greedy/float proposal rankings not global partition optimum. Final selected-model KL intervals from original rational weights and directed finite-horizon occupancy; width <1e-6 bits independent of float ranking. Resource selector: best proposal under state index cap m<=2^b, then best proposal under its actual zlib byte cap without state cap. No arbitrary scalarization. Code bytes include header, not common decoder/zlib nor posterior or temp expansion; generation sample state index differs from m-entry scoring belief.

| States | E/G/T/pi bits | Raw wire B | zlib B | upper path KL bits/256 |
|23 exact|4/4/4/4|8553|3765|0|
|16|4/4/4/4|5052|2998|38.493831948663|
|10 storage choice|4/4/3/2|2664|1611|127.831196731583|
|8 state cap|4/4/4/4|2432|1612|144.377802880366|
|4|4/4/4/4|1674|1066|248.034507827430|
|2|4/4/4/4|1433|858|358.475373475273|
|1|4/4/4/4|1348|775|430.251087381638|

16-state saves 767 B durable zlib (20.37%) vs exact original same compression; reference-model expected KL upper 0.1503666 bits/byte. Every-word ratio c=0.7479237,d=0.00013689 very weak. At same 1612 B archive cap, 10state mixed precision 1611 B, improves expected certificate by 16.5466061488 bits/256 against 8state four-bit. However active posterior/index memory and raw wire larger, not dominance under all resources. No natural-language NLL/semantic quality/speed claim.

Adaptive pair certificate on exact same 16state selected CP: 368 pair states, named coefficient arrays 7,039,472 B (not overall RSS), 33 coefficient bits /13 value bits, 12.44 s CPU. Directed KL menu interval [37.75375612726,39.29405959790] bits/256. Upper worse than ordinary deterministic 38.493831948663, hence no certified improvement at this precision/cost. Select ordinary upper; no claim true dynamic optimum worse and no repeat at higher precision. Full end-to-end model menu/code/certification/pair attempt 44.124 s CPU, includes 25.596 s group/code preparation, exact ordinary certs and pair. No hardware throughput measurements.

## 5. Artifacts

All files share prefix pretrain_architecture_stochastic_lift_ and date 20261231. .py exact decoder/solver; bench .py sources only original weights; results .json exact intervals, rank witness and group maps. SLM1_16state, SLM1_8state, SLG1_10state .hex usable CPs, frontier_checkpoints .json all selected alternatives (one storage tie raw4B larger, not useful). Factor(bytes.fromhex(...)) with caller reset DOC256; normalized raw law/observe. tests .py: 334 assertions in .103 s, zero-fiber/STOP projection, static incompleteness, exact overlapping cover, exhaustive dyadic envelope, exact maximal coupling, independent finite-menu Bellman, enumerated raw KL check and OOV stream. All constructed controls independent of data. Exact selected CPs no reuse of original eval. No further reruns.

Useful next step: joint architecture/operations/state precision directly learned from real raw data with the certified causal cost, not repeated variants of this frozen model. Exact rank shows state shrink truly lossy; causal extension provides rigorous sufficient objective despite no deterministic bisimulation. This is a structural compiler and model-generated upper, not completed reasoning LM.