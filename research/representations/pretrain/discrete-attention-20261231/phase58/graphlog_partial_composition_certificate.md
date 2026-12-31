# Frozen learned binary relation table: exact CP-only nonassociativity obstruction

Independent critic, 2026-12-31. Root explicitly authorized one weights-only diagnostic. No TRAIN raw, TEST, archive body, or new fit was accessed. Source/model unchanged. The structured GraphLog v1.0 rule_0 BCA2 composition CP is 313 bytes, SHA256 48b8616c3287cccda6308107c33a1f49068cf78d79a38136c5021cdb3e21b652 (previously verified full freeze). Exact decoder in binary_composition_learning.py. This is a theorem about the fitted finite table, not GraphLog ground truth, raw language reasoning, or heldout accuracy.

## Partial deterministic projection

For each of the 21 installed conditional rows, define the length-decreasing rewrite ab→c where c is its unique argmax output label. The checkpoint has 20 distinct opaque label IDs; all 21 installed rows are spike rows. Exact minimum top-minus-runner is m=229/256. Do not define missing rows by the default base when asking whether installed partial operation can be associatively completed.

All critical length-3 overlap triples (a,b,c) with both ab and bc rules installed were enumerated once from the CP. Results:
- Total 25.
- Joined (same final single atom or same irreducible pair): 0.
- Nonjoined with one second-step missing: 12.
- Nonjoined with both second-step missing: 11.
- Both second steps installed, fully reduced distinct atoms: 2.
- Distinct missing pair cells among nonjoined residuals: 29.

First missing cases: (4,6,6) reduces left to (16,) via (12,6), right remains (4,4); (4,6,16) leaves distinct irreducible pairs (12,16) and (4,14). Such missing constraints are unresolved for total completion, not a proof of impossibility on their own.

Hard witness 1: triple (4,18,10), installed 4*18=12, 18*10=8, 12*10=6, 4*8=10. Fully reduced distinct labels 6 and 10.
Hard witness 2: triple (19,9,9), fully reduced respective labels 19 and 13.

This one-symbol replacement system terminates by strict length decrease, disjoint redexes commute, all local nontrivial overlaps are exactly triples. By Newman's lemma, global confluence iff every critical overlap joins. Here the system is not confluent. More strongly, any deterministic total binary operation on these distinct labels extending all 21 argmax rules violates associativity on each hard witness, independently of any values supplied for the missing cells. A deterministic associative quotient that must preserve the distinct public label outputs cannot hide that conflict.

## Actual stochastic law, separate from the projection

Argmax disagreement alone would not prove nonassociativity of the stochastic table. But here each chosen atom in every installed row has exact probability at least m=229/256 (its margin lower-bounds top mass). For either fully specified witness, each bracketing assigns probability at least m² to its distinct chosen atom: the indicated first-stage result and indicated second-stage result jointly have that probability, while other trajectories only add nonnegative mass. If left assigns atom x and right assigns a different atom y, left law P(x)≥m², right law Q(x)≤1−Q(y)≤1−m², hence TV(P,Q)≥2m²−1=19673/32768>0.6003. This proves exact current full stochastic binary operation is nonassociative on reachable one-hot leaves, with identity public label readout. It does not say all-bracket average is incorrect, nor rule out a different learned partial proof semantics.

## Reproduction (weights only)

Decode the frozen composition CP, build dictionary R[(a,b)]=unique argmax of M.rowlaw(r) for actual installed M.rows. Enumerate product(range(C),repeat=3); where (a,b),(b,c)∈R, define l=(R[a,b],c), r=(a,R[b,c]), L=(R[l],) if l∈R else l, U=(R[r],) if r∈R else r. Count L==U, both final unequal, exactly one final, neither final. Minimum exact top margin from every row. Executed one read-only Python exact Fraction pass, no dataset. No second run necessary. Model's actual frozen evaluator remains all-shortest-path/all-binary-bracket normalization, not this projected rewrite.

Decision: preserve nonassociative chart or certified low-bit approximation. Do not replace it by associative folding based on an attractive latent semantic assumption; do not retune the closed official TEST. A future separately declared partial-proof family may learn different semantics, but requires independent evidence and full actual code/resource accounting.

