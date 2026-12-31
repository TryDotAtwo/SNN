# Information loss of class bigram vs run-preserving type factorization
Independent critic, 2026-12-31. Let empirical adjacent source/target raw symbols be X,Y, including BOS and EOS under one shared stopped-document protocol, N adjacent pairs. Deterministic type labels A=φ(X), B=φ(Y), BOS/EOS in own classes. Fit unlimited categorical MLE rows of the declared factorization (no smoothing/code yet). Full raw bigram loss N H(Y|X).

For Brown-style class bigram q(Y|X)=q(B|A)q(Y|B), the empirical optimum loss is N[H(B|A)+H(Y|B)]. Since A=f(X) and B=f(Y), exact excess over full raw MLE is
   N [I(B;X|A) + I(Y;X|B)].
Thus first term is lost dependence of destination type on raw source within its type, second lost dependence of target raw symbol on source conditioned on target type. All terms nonnegative; equality iff both conditional independences hold on observed support.

For run-preserving raw model, define E=1[A≠B]. At current raw X, use exact empirical categorical within-type next symbol vs EXIT; when EXIT, choose destination type given source type, then raw entry symbol given destination type. The optimum empirical loss is
   N H(E|X) + N P(E=0) H(Y|X,E=0)
   + N P(E=1) [H(B|A,E=1)+H(Y|B,E=1)].
Chain rule gives exact excess over full raw bigram
   N P(E=1) [I(B;X|A,E=1)+I(Y;X|B,E=1)].
All information inside a type/run is preserved at MLE; only cross-type raw dependence is compressed. Zero probability EXIT cases contribute zero. This is not a claim that the second loss is always lower than first after paying code or smoothing; models differ in parameter count and support, and empirical ties can differ on unseen inputs.

Actual root lexical_types.py and lexical_run_types.py sufficient-count empirical delta formulas audited: CBG1 includes allowed class transitions (EOS target, BOS not target) and within-class raw target frequency; CRG1 separates within-type transition counts, per-raw-source EXIT count, off-diagonal class edge counts and per-raw-target entry counts. Merge removes former inter-type edges between two joined groups, adds those raw transitions inside newly merged class, updates outgoing/entry totals. KT smoothing properly normalized in each conditional. All actual hierarchy merge chosen greedily by empirical objective, then best actual KT stopped-NLL+wire over that chain, not global partition optimizer. Actual counts/encoder sufficient to deploy law, no standalone decoder replay in source. On 2,814,503 nested former FIT raw bytes/4,923 docs, CBG86 classes 7,038,488.5388 nats plus 9,363B wire; CRG87 classes 7,037,344.3559 nats plus9,670B wire. Second lower raw by1,144.183 nat but 307 extra B costs1,702.369 nat, worse priced by558.186. EOS likelihood included on every doc, cannot directly compare against prefix/EOS-free raw LM NLL. No external test, no semantic-type or global no-go claim.
