# All-future predictive domination is undecidable, even with full-support proper raw laws

Parent-approved general limitation on exact robustness certificates for low-bit predictive state, not a corpus or model family sweep. Primary sources: G. Rote, *Probabilistic Finite Automaton Emptiness Is Undecidable for a Fixed Automaton*, MFCS 2025, https://doi.org/10.4230/LIPIcs.MFCS.2025.86 (Theorem 1(b), Theorem 7; original PFA emptiness due to earlier work Nasu–Honda/Paz). H. Gimbert and Y. Oualhadj, *Probabilistic automata on finite words: Decidable and undecidable problems*, ICALP 2010, DOI https://doi.org/10.1007/978-3-642-14162-1_44 (gap/value amplification; Rote states corrected generalized form). D. Chistikov, S. Kiefer, A. Murawski, D. Purser, *The Big-O Problem for Labelled Markov Chains and Weighted Automata*, CONCUR 2020, DOI https://doi.org/10.4230/LIPIcs.CONCUR.2020.41, extended https://doi.org/10.46298/LMCS-18(1:40)2022, establishes broader all-word ratio undecidability. No priority claim for automata containment; explicit construction here relates it to canonical predictive-hull and positive-ticket error optimization.

## Reduction to fixed-threshold proper prefix dominance

Given a finite probabilistic automaton with input alphabet A, nonnegative rational stochastic matrices M_a, rational prior π, acceptance vector f∈[0,1]^n and cutpoint θ∈(0,1). Its acceptance on w is F(w)=π M_w f. The strict emptiness problem asks if any F(w)>θ and is undecidable.

Construct output-only finite proper stochastic generator P. At every PFA-state occurrence, with probability 1/2 emits one uniformly selected input letter a∈A and transitions by M_a, with probability 1/2 emits one of two new distinct markers '+' or '-' with acceptance f_i or complement and then enters a common tail state. Tail emits a third reserved symbol z forever. Every row over emitted symbol and next state sums1. P is a proper law on infinite raw sequences, and pre-marker segment terminates a.s. Generator Q emits exactly same input-letter prelude, but uses constant accept chance c=λθ at marker, λ=1/2. Then

P(w+)=κ^{|w|}(1/2)F(w), Q(w+)=κ^{|w|}(1/2)c, κ=1/(2|A|).

Before marker all prefix masses equal, and after marker both suffix laws identical. Reject-marker ratio always safe: 1-c≥λ ≥ λ(1-F(w)). Hence Q(u)≥λ P(u) for **every finite raw prefix** u iff F(w)≤θ for every PFA input w. Unsupported/illegal prelude/tail prefixes have both P,Q mass0, no false counterexample. Thus exact fixed rational factor λ=1/2 all-prefix dominance is undecidable. This is not λ=1: at λ=1 normalization makes dominance equality, and finite predictive-basis equality decidable.

## Strictly positive full raw support and one fixed hull

To remove all raw-prefix zeros, introduce any proper IID source R with strictly positive rational probability for every raw symbol (including reserved z), and S which emits reserved z forever. Choose fixed rational 0<ε<1. Use disjoint union of P,Q,R,S state machines (the common tail may be shared) and two initial mixtures

P'=(1−ε)P+εR,
Q'=(1−ε)Q+λ ε R+(1−λ) ε S.

These are proper normalized laws with **every** finite raw prefix probability positive, hence every next-symbol conditional positive at every raw history. This is not a claim of all hidden T_y entries strictly positive. Difference
Q'(u)−λP'(u)=(1−ε)[Q(u)−λP(u)]+(1−λ)εS(u).
If old dominance true, new true. Any violating witness w+ starts in input letters or '+', never z, so S(w+)=0 and violation exactly preserves. Consequently full-support proper generator dominance with fixed threshold undecidable.

The disjoint union puts both predictive laws in **one finite rational positive-generator predictive hull**, not incomparable alphabets or different hidden-state conventions. Stronger fixed-kernel claim: Rote Theorem 1(b) has six fixed positive doubly-stochastic 7×7 input matrices, single accepting state, θ=1/7, only varying initial π (rational instances from construction). Our added constant marker source c=1/14, common tail, full-support R, and z-only S fixed too. Thus one fixed finite output kernel (at most 11 hidden states, nine raw symbols) with one fixed Q' initial law and a varying rational P' initial law already has undecidable dominance. The unbounded rational input precision is essential; no undecidability claim within a single finite bit-grid of possible states and fixed checkpoint (finite possibilities). No need to know this theorem's fixed matrix entries to apply its existential reduction.

## Even uniform additive approximation of the best global factor

For arbitrary supplied rational generators, let λ*=inf_{u finite} Q'(u)/P'(u). Rote Theorem 7 states general gap amplification: from a PFA instance one can construct another whose supremum acceptance is at most θ_B in no-case, or 1 (arbitrarily close) in yes-case. Choose θ_B=1/2. Add an extra identity-transition input letter; it does not increase supremum but allows any successful input be padded to arbitrary length preserving acceptance. Construct P,Q and full-support smoothing as above with θ=θ_B and λ=1/2,c=1/4. Choose R's per-input-letter probability κ/2; remaining positive mass assigned to the three marker/reserved symbols. No-case gives λ*≥1/2.

Yes-case can choose w with F(w)→1 and |w|→∞ using identity padding. For witness w+ the z-only S has zero mass, and R(w+)=(κ/2)^{|w|}R(+). Therefore

Q'(w+)/P'(w+)= [(1−ε)c/2+λ ε 2^{−|w|}R(+)] / [(1−ε)F(w)/2+ε 2^{−|w|}R(+)] → c=1/4.

Thus yes-case λ*≤1/4. A uniformly always-terminating algorithm approximating λ* with additive error strictly below1/8 would distinguish cases, impossible. This stronger gap argument allows variable supplied kernel (Rote explicitly notes amplifier does not preserve fixed transition matrices); no fixed-kernel additive-gap claim.

## Constructive decision boundary

Exact equality of complete future raw laws remains decidable via finite span of rational T_w1. Bounded known horizon H domination is decidable by finite word enumeration or sound shared-state certificates/branch pruning (no generic polynomial claim), as are many restricted subclasses. Unbounded arbitrary-order dominance failures are semidecidable by enumerating finite witnesses and exact rational comparison. But there is no universal always-terminating exact or uniformly small constant additive approximation to the best robustness factor on the unrestricted rational model class. This justifies using sufficient positive coordinate/convex decomposition domination, exact verified special quotient, or a declared finite horizon with honest unresolved state rather than promising the globally best all-future approximation. It does not establish an impossibility of useful low-bit training or of good typical predictions; source distribution/structural priors and actual resources matter.

Companion /agent_notes/pretrain_critic_predictive_domination_undecidable_20261231.py implements the generator transform for arbitrary rational PFA input (not a solver of undecidable problem). 6,248 finite exact prefix controls on 8 small rational examples verify full raw positivity and precisely predicted violations (50); additional identity-padded acceptance=1 case ratios 2/7,13/50,769/3074,12884901889/51539607554 approach1/4 as proven. Tests check algebra, not the undecidability theorem. No corpus or fitted data.
