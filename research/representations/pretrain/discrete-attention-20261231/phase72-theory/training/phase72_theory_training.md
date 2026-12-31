# Learned compositional syntax and joint latent path-controller birth

This annex gives two executable finite-model constructions for low-bit learning from opaque answer observations. Neither construction assumes an arithmetic operation table, a kinship ontology, or a supplied semantic parse tree. The experiments below are constructed controls, **not natural-language generalization, end-to-end language-model quality, or hardware throughput results**. The finite answer law can be incorporated into a raw generative model through a separately priced proper launch and fallback; that full raw score is a distinct test.

## 1. Observable precedence, arbitrary learned operations (OPG1)

Let a finite carrier be (A), and each opaque binary operator (o) have an arbitrary learned total map (A^2\to A). A deterministic infix syntax is a total precedence preorder with common left or right associativity per ties. Its parse is the Cartesian tree of operator occurrences: the weakest precedence is the root, with rightmost root for left association and leftmost for right. Explicit grouping recurses.

For an ordered pair (a,b), define the mixed rotation identity
\[
 b(a(x,y),z)=a(x,b(y,z))\quad(\forall x,y,z\in A).
\]
Call the pair essential if the identity fails. A self-pair is ordinary associativity.

**Theorem (observable syntax quotient).** Two such precedence syntaxes with the same operations are denotationally equivalent at all expression lengths if and only if their ordered reduce/shift decisions agree on every essential pair, provided each carrier value has an independently writable atom or unambiguous grouped expression. Without this accessibility premise the condition is sufficient, but necessity need not hold.

Necessity follows by evaluating a distinguishing two-operator triple. For sufficiency, move the desired new root up its ancestor path in the old Cartesian tree. Every crossed pair reverses relative occurrence priority and hence is a changed ordered comparison; each corresponding binary rotation preserves value. This operation splits the old tree into its old-priority Cartesian prefix and suffix trees. Recursively convert the two sides. Thus the result applies to unbounded length, repeated operators, and tied levels.

The total-preorder premise is material. Nontransitive pair comparison tables do not have this equivalence guarantee: changing only a neutral (f,g) comparison can change which later (f,h) comparison is ever consulted. For example, (g) is left projection and (f=h) returns the complement of its second binary operand. With (g,h) reduce, (f,h) shift, changing (f,g) can yield (((a f b)g c)h d) versus (a f((b g c)h d)) with different outputs. Also, if every legal lexical tokenization of every observed input has at most one operator within each independent group, precedence has no effect on their likelihood. No data-derived precedence identification is then possible; code preference is not evidence of hidden syntax.

### Feasible, compact weak-order syntax

An ordered reduce decision (R(a,b)=1) imposes (p_b\le p_a), with equality only on a left-associative level. Shift imposes (p_a\le p_b), equality only right. In the directed nondecreasing constraint graph, every strongly connected component (SCC) is forced tied. Feasibility is exactly consistency of its internal required associativity labels. Distinct SCC levels in deterministic topological order give a solution.

Minimum packed rank byte length for a fixed comparison signature can be found by searching downsets of SCCs. For a chosen next level's associativity bit, greedily place the maximal admissible closure in topological order. Given an associativity sequence, earliest placement is valid: moving a predecessor earlier never tightens any later nondecreasing constraint. Breadth-first search over downsets therefore minimizes the number of levels, and the packed rank length is monotone in that number. A bounded search returns a feasible SCC extension without claiming minimum length.

OPG1 encodes actual opaque output spellings and base tickets (OPB1), atom state assignments, operator spelling keys and arbitrary finite tables, optional opaque group delimiters, proper fallback/native odds, and syntax. Each table chooses actual dense packed or sparse default encoding. Syntax can use packed levels or only the essential ordered comparison bits; decode the latter by SCC feasibility. The actual code includes the canonical SCC rank alternative so wire roundtrip is exact. The minimum-level solver minimizes the packed rank alternative when complete, and the shorter actual wire is used.

### Raw lexical ambiguity and joint learning

A trie generates all token/role arcs. A unique lexical path admits direct evaluation. Otherwise a positive substring chart uses the weak-level grammar
\[
 E_l\to E_l\ o_l\ E_{l+1}\mid E_{l+1}
\]
for a left-associative level, with the symmetric right recursion for a right-associative level. Optional group tokens wrap (E_0). Every valid lexical-role tokenization has exactly one tree for fixed syntax; sum all resulting denotation counts, divide by the total count, and mix with the proper base. If no valid parse, use the base. This is a proper finite answer-bank conditional law, not a general raw STOP law.

To learn unknown atom values, operation cells and comparisons jointly, first compile the legal lexical-role path DAG (position, expecting atom, group depth). Exact path and token counts admit or refuse expansion before storing a large forest. A partial semantic chart allows a root only if all required precedence comparisons are feasible under the SCC constraints. It combines possible operand and table-cell values, relaxing consistency among children only to obtain an upper bound. The observed target upper numerator counts tokenizations whose possible value sets include the target; the exact denominator is the number of all legal tokenizations, independent of semantic parameters and precedence. This is not a likelihood of a chosen segmentation.

Finite branch-and-bound covers unknown atom/table domains and, once operations are fixed, every unassigned essential comparison. It uses physical dense/sparse table fee lower bounds, actual wire framing, and proper conditional target score upper. Leaf authority is always the actual decoded whole-input likelihood and wire, with OPB1 available as an OFF competitor. A separate hard-version mode requires every legal native path to yield the observed target; it is not substituted for soft likelihood. Partial comparison restrictions admit behavioral classes with some satisfying representative; neutral hidden syntax choices need not survive denotation canonicalization. Resource caps give unresolved upper bounds, not false exclusions.

### Active syntax acquisition

For known executable operators, construct actual raw two-operator witnesses. A candidate is pair-isolating if every legal lexical path has that same ordered pair and every left (respectively right) denotation agrees across paths, with the two results distinct. Tokenization may be ambiguous. The active observation contract is a deterministic native denotation response, not a noisy sample from the mixed fallback law. Retain Pareto-distinct query+answer byte costs for the two outcomes.

An essential bit is forced exactly when only one of its two SCC extensions is feasible. Entailed additions preserve the feasible set. Minimax acquisition over symbolic partial comparison closure has recurrence
\[
 V(R)=\min_q\max_{r\in\{0,1\}\text{ feasible}} (c(q,r)+V(\operatorname{cl}(R\cup\{q=r\}))).
\]
Terminal closure fixes all essential bits. It does not require enumerating total orders. This is exact over the declared accessible direct-probe menu, not all possible longer or grouped queries. If resource capped, querying every currently unresolved accessible pair supplies a robust upper when all are accessible. An inaccessible pair may still be inferred from other relations.

### OPG1 controls

* 74 K=3 weak-order parsers for arbitrary opaque tables gave 12 observable classes, 66 distinguishing class pairs, and 32,116 matching same-class denotation controls. Partial constraint/minimum-level solutions matched all 74 parsers in 200 systems (99 feasible). Independent token-path enumeration agreed with the positive raw chart on 254 overlapping-token/group strings, including 37 with multiple valid paths. Core suite 0.404 s, 11.65 MiB measured process peak.
* Complete joint soft paid finite search: two unknown atomic mappings, two arbitrary binary operation tables, unknown precedence, 40 distinct raw Q/A inputs (2 atoms, 6 single-operator, two predetermined shallow cells absent, 32 depth-two; no longer source expression). Repeated evidence count 66 was derived from the actual 32-byte dense+rank extension ceiling and exact wrong-row margin, not chosen by fitting. Proper gate odds (1,7). The 41-byte decoded optimum recovered both tables and all-length equivalent syntax, with exact log₂ paid ratio in [2154,2155]. 730 nodes, 356 pruned, 7 decoded leaf replays. Independent 10,240 full-model enumeration agreed; learner 1.511 s including prep, direct reference 1.825 s excluding common prep. This is not a general speed result or natural semantic evidence.
* Known-table direct probes: 12 observable classes, 4 essential comparisons, 81 actual candidates to 8 Pareto probes, exact minimax worst 30 query-and-answer bytes versus query-all upper 32. Independent finite version-space DP agreed; all 74 parsers replayed. Symbolic 57 states vs explicit 45 in this small case (no speed claim). One overlapping lexical example had no direct pair-isolating probe, not proof of global raw unidentifiability.

## 2. Joint lexical type/action and endpoint readout (PAC1)

Given a finite input-only weighted path menu for each source/query, learn a transformation assigned to each opaque byte feature key. Identical transformations are semantic action types; no one-edge answer labels or gold internal states are required. An ordered edge feature set can be composed in declared canonical key order, while retaining chronology of directed edges; a categorical edge key is another offered representation. This is not a claim that this fixed feature order is the universal best syntax.

The smallest nontrivial deterministic controller includes **all four** two-state transformations: identity, swap, reset0, reset1. No parity arithmetic is supplied as the target. Choose start state 0 by gauge. Let (e_i) be the exact input-only path weight on final state 1. State 0 emits the existing proper positive (B_i). State 1 learns a nonnegative dyadic ticket vector (k), (D=2^b), (K=\sum k_y<D), retaining positive base reserve:
\[
 q_i(y)=B_i(y)+e_i\,(k_y-K B_i(y))/D .
\]
Unknown path alternatives are marginalized, not selected from the answer. With readout OFF, all action maps have exactly the base law; with all identity actions, the active readout never occurs. Thus independent edits at the neutral point can have no effect while their joint birth does.

PAC1 pays actual feature keys and transformation tags (uniform action or packed mixed), the inner base wire, framing, and a canonical dyadic row using the minimum actual dense, sparse explicit, or bitmap support encoding. All-zero readout or globally unreachable active state is exact OFF.

### Complete two-state monoid quotient on finite observed paths

For a fixed set of reset keys, the endpoint on a path is the value of its last reset XOR the parity of selected swap occurrences after it, or start zero if no reset. Hence it is an affine GF(2) system. The reset value columns are disjoint nonempty masks of paths on which that key is last; their rank is the number of observable reset keys. A reset key never last can be deleted, preserving all observed endpoints and reducing code. Adding resets only moves last positions forward: a shadowed key cannot become last again in a superset. Therefore canonical reset skeleton enumeration can safely skip shadowed sets.

Quotient swap columns modulo the free reset-value span, using one pivot path per reset. A zero quotient column is removable; duplicate columns need only the cheapest key by actual field bytes, because reset values can compensate the difference. The finite syndrome subset DP retains Pareto (selected count, key field cost) at each quotient syndrome. Actual count header and packed/constant tag prices are monotone; zero-swap uniform-reset forms are covered. Enumerate free reset label bits to recover all full endpoint patterns. For each exact weighted occupancy vector, retain the least actual action code. This quotient is **FIT path-law equivalence only**, not all-future behavior. A complete admitted search covers all four-action maps on the offered keys; its worst-case cost remains exponential (minimum-code binary syndrome decoding is generally hard). Direct whole-map enumeration remains a reference/fallback. 

For fixed occupancy, the all-use target ratio is (1+e_i(k_{y_i}/B_i(y_i)-K)/D). With total ticket K and width b fixed, likelihood factors separate by target class. Exact integer simplex DP tracks assigned mass, support count, and primitive odd ticket; plain factors plus local sparse ULEB fee mode cover actual dense/bitmap and explicit sparse row encodings. All requested canonical widths are scored with actual decoded whole paths. Include smaller canonical widths if claiming a full reducible larger dyadic grid.

At OFF the signed ticket gradient is
\[
 G_j=\sum_i n_i e_i\left(\frac{\mathbf1[y_i=j]}{B_i(y_i)}-1\right).
\]
If every entry is nonpositive, concavity excludes any strict raw improvement at that occupancy, independent of precision. An independent per-target chance ceiling and minimum actual physical row fee can exclude additional classes. No per-edge supervision is needed.

### Scalable code-aware two-key joint birth

For many raw keys, an exact initial menu of at most two nonidentity keys is useful but is not the full action architecture. Let (s_f(p)) be the endpoint state under one feature action on path (p). For arbitrary actions at f,g,
\[
 s_{fg}(p)-s_f(p)-s_g(p)=0
\]
outside their shared presence support, and is in [-2,1] inside. Let (r_{p,j}) be the exact weighted endpoint residual for path p, obtained by summing its observation weights and the above label residual. Choose
\[
 W_p=\max(0,\max_j r_{p,j},-2\min_j r_{p,j}).
\]
Each feature (u_f) is the maximum single-action gradient (including zero). Then every pair's best gradient is at most (u_f+u_g+\sum_{p\in P_f\cap P_g}W_p). By log concavity and \(\ln2>2/3\), raw bits gain is at most (3G_{\max}/2). An actual physical lower fee for both keys gives a necessary weighted intersection threshold for a paid pair, even when every single effect is zero. Weighted prefix inverted join is exact for positive shared weights (the earliest common positive-weight posting lies in both retained prefixes); negative thresholds admit wildcard/direct fallback. All nine pair action combinations are computed from actual last positions and parity suffixes, including both resets and noncommuting mixed actions. Do not sum standalone paid gains or discard pairs simply because individual edits failed.

### Cheap singleton/readout optimization and streaming

All one-bit positive-reserve readouts are one-ticket spikes. For any singleton output at canonical width b, with odd positive gate ticket k, log likelihood is concave in k. Exact adjacent product signs locate the unpriced discrete optimum; actual ULEB(k) tariff plateaus and clamp find the paid optimum. This can seed an all-row solver. From any positive anchor z, the simplex tangent upper uses \(\max(0,\max G)-G\cdot z\), with the exact whole anchor likelihood and minimum actual row fee. If it cannot beat the incumbent, all rows (including other widths) are excluded. A conservative finite global precision bound also follows from actual code: total strict paid extension bytes E are bounded by the target-loss ceiling /8. Dense and bitmap support require at least b packed bits; sparse ULEB tickets are each below \(2^{7E}\). With \(U=\sum_i n_i/B_i(y_i)\), any positive paid gain must have \((3/2)U K/2^b>8\). Thus b is finitely bounded by E and U, without claiming tractable enumeration.

Compact occupancy keys retain observed weighted endpoint equality exactly, rather than dense per-observation tuples. A streaming bank flushes at an actual encoded key+actionwire payload cap; later cheaper representatives can be scored again. A bounded cache suppresses same/higher-cost representatives already completed or excluded; eviction only adds work. Weighted target/occupancy profiles are sufficient for exact row scoring. For denominator2, a single shared negative factor \(\prod_i(1-e_i/2)^{n_i}\), then label-specific positive corrections, scores every spike without a ticket DP. Every strict candidate is replayed through the original decoded whole path law. Pair ordering by certified feature slack changes search order, not admission. Generation/score caps and pending batches are explicit; whole-array/Python metadata, exact limbs, and physical wall/RSS are separate.

### PAC1 controls

* Constructed endpoint-only joint interaction with 6 raw keys, 8 paths, two alternatives per observation: all 18 single-key nonidentity action gradients nonpositive, action-only/readout-only exact base. Repetition 103 derived from actual 15-byte fee inequality. Complete four-action search selected two swap actions and one-bit ticket row, base 4→19 bytes, exact paid ratio \(3^{206}/2^{326}>1\). All 4,096 direct maps agree on the minimum code for 17 positive occupancy classes; algebra 28 canonical reset skeletons, 20 shadows, 184 endpoint offers, 0.0117 s vs direct 0.1710 s. Six row profiles solved, eight zero-credit and three bound-pruned. This is a designed joint-information control, not discovered natural semantics.
* Mixed fractional latent paths: all 256 full maps, 129 occupancy classes exact; permutation sector all 16 maps exact. Categorical readout at C=3, canonical bits1–3 agreed with all 119 rows. 
* Large-menu initial pair control: 53 keys, 105 paths, 104 observations, each individual action gradient zero. Actual fee filter admits three keys: three generated pairs versus 1,378 direct pairs; all 168 generated action maps versus 12,561 direct maps, same three potentially paid occupancies and 19-byte exact optimum. 0.00375 s prep+pair bank vs 0.2039 s direct; 54 independent mixed suffix endpoint checks. The join chose direct among remaining admitted keys, not a claimed inverted-index speed in this particular fixture.
* Singleton gate optimizer: exact 405 candidate spike-row comparison, 119 all-row tangent upper checks, best width2, 30 exact adjacent signs, 15 tariff finalists. A constructed continuous optimum at width1 had exact tangent excess0 and minimum fee, certifying all widths without full row DP. Suite0.153 s.
* Streaming compact control on same constructed pair menu: actual compact batch payload cap9 bytes (one key+action example), cache peak14 bytes, three scored profiles, same exact paid19-byte model. One-pair generation cap still retained that positive candidate using score reserve, with explicit incomplete status and 512-bit universal raw upper. 27 fractional weighted profile comparisons and direct all-label one-bit score agreed. Streaming0.0187 s; full new control suite0.0694 s. These payload figures exclude Python dictionary/object overhead; no natural speed extrapolation.

## Executable files and method boundaries

Core standard-library files: operator_syntax.py, operator_syntax_fit.py, operator_syntax_active.py, path_action_controller.py, path_action_pair.py, path_action_spike.py, path_action_stream.py, compact_occupancy.py. The pair generator reuses the previously verified weighted prefix Join from interaction_birth.py; no lexical data is read by these modules. Their matching *_test.py and *_checks.json are constructed source-only controls. The explicit declared finite candidate spelling/feature bank, deterministic controller size, and precision menu are not a universal architecture optimum. Actual causal raw full-stream acceptance, held-out quality, and full training/inference physical cost remain separate.

Primary prior: Floyd operator-precedence parsing and operator precedence automata/languages (https://epubs.siam.org/doi/abs/10.1137/140978818); higher-order precedence languages (https://arxiv.org/abs/1705.09093); Dechter bucket elimination (https://ics.uci.edu/~dechter/publications/r48b.pdf); Bayardo, Ma, Srikant all-pairs prefix joins (https://www.bayardo.org/ps/www07.pdf); Angluin-style symbolic weighted automata learning (https://proceedings.mlr.press/v153/suzuki21a.html); Berlekamp, McEliece, van Tilborg syndrome decoding complexity (https://authors.library.caltech.edu/records/aw9vs-ann16). The standard parsing, graph, dynamic programming, mincut or linear-code primitives are not claimed as novel; the contributions here are precise joint observable-law and actual-code applications with executable certified finite searches.

