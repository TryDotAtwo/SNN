# Exact factored tree equivalence and the raw-law decidability boundary
2026-12-31. Source-only, no natural source/checkpoint reads. Stronger neutral replacement certificate for TYP1/SEF1, complementary to undecidability of arbitrary raw conditional equality. No repeated experiment/retuning.

## Decision and prior
A general raw reasoning architecture cannot depend on an always-complete finite structural replacement test: positive native support is already as expressive as CFG membership. Conversely many actual architecture/weight changes are same-derivation-law changes, for which classical weighted-tree linear algebra gives a complete test, but explicitly expanding arity tensors is wasteful. Use actual factored list-state representation, then exact unknown rational input-character discovery. Direct raw finite tests are only distribution/horizon-scoped, not general equality. Preserve old exact provider if stronger certificate rejects/refuses and no independently sufficient raw test/contract. 

Sources: E. L. Post, *A Variant of a Recursively Unsolvable Problem*, Bull. AMS 52 (1946), 264–268 (binary nonempty-word PCP undecidability); H. Seidl, *Deciding Equivalence of Finite Tree Automata*, SIAM J. Comput. 19 (1990) 424–437, https://doi.org/10.1137/0219027 (field-weighted tree equality via saturation, arithmetic-cost scope); S. Kiefer, I. Marušić, J. Worrell, *Minimisation of Multiplicity Tree Automata*, LMCS, https://lmcs.episciences.org/3224 (unit arithmetic vs bit complexity, forward basis actual trees). Classical tree equivalence is not a new result here; factorized arbitrary-arity bond-span implementation and exact rational input-character lifting are the useful constructive bridge.

## Raw-law obstruction (even 0/1 potentials and constant native output)
Fix a finite byte alphabet Σ disjoint from frame marker, nonempty-word input x. Any CFG in Chomsky normal form for a language L⊆Σ⁺ can be encoded in the actual TYP1 source syntax. Have one leaf syntax rule X=(a) for each terminal, and one binary syntax rule X=(0,1); ALL outputs the same nonempty literal z, omitting child outputs. Parent latent types are CFG nonterminals, root weight one at start type only. Child-list control states are all required RHS suffix sequences for binary productions A→BC, incl empty and singleton C. Exit only empty. Transition consumes exactly first required type u and moves to suffix; coefficient1. For binary rule start in q=(B,C) at parent type A exactly when A→BC; for terminal rule start empty at A iff A→a. All coefficients0/1 (duplicate productions irrelevant), exact well-founded finite input syntax: leaf consumes literal, binary children nonempty shorter. Every positive derivation corresponds to CFG derivation, and vice versa. Thus partition Z(x)>0 iff x∈L, native conditional point mass δ_z when available, otherwise exact base fallback.

For completeness CFG universality undecidable even fixed finite alphabet and nonempty inputs: binary-word PCP instance (u_i,v_i), encode index sequence by unary index words a^i b, delimiter #, suffix reverse of concatenated chosen top words over 0/1. L_u consists of valid nonempty encoded sequence+suffix checks, L_v analogous. Each is deterministic CFL: bounded finite index counter while reading each code, push fixed tile letters, then pop/check suffix after delimiter, reject malformed; complement within Σ⁺ is CFL by deterministic total acceptance with endmarker. Intersection nonempty iff PCP has solution. Union of complements is effective CFL, universal on Σ⁺ iff no solution. Convert to CNF on nonempty language, preserving universality. No alphabet or input length depending target answer; fixed a,b,#,0,1 sufficient.

Use common proper full-support stopped raw output B and fixed gate 0<g<1 to define Q_L(.|x)=(1−g)B+gδ_z on available x, and B if unavailable. Model Q_Σ uses universal grammar. Equal for all x iff L universal. For any missing x their TV difference is exactly g(1−B(z)); choose fixed g=1/2 and B(z)<1/2 to get >1/4. On strings outside Σ⁺ define same fallback both. Therefore no universal decision procedure for all-input equality, or even worst-case conditional TV≤1/4 vs >1/4, for this finite lowbit typed architecture. This is a reduction in the declared general class, not a claim about ordinary finite DFA or every restricted grammar family. If desired pick common proper positive source distribution on Σ⁺ and disjoint raw marker, then joint complete stopped raw law equality also equivalent to CFG universality, although joint TV can be arbitrarily small for rare missing inputs (no fixed-gap joint claim). Every finite x conditional mass exactly computable, so non-equivalence semidecidable by finite event enumeration; equality cannot in general have a total complete certifier.

No computable CP-size-only distinguishing horizon for general all-input equality: if such f(B) existed even just for the above reduction, enumerate all x≤f(max CP bytes), compute one exact event probability at z, decide universality. Finite bounded actual CP set may have a nonconstructively finite max witness, not a computable universal bound. This forbids treating extensive finite validation as structural equivalence proof and explains why necessary resource restrictions/stronger sufficient certificates matter.

## General exact same-labelled-tree law certificate without arity tensors
A weighted ranked constructor alphabet represents synchronous derivations. Two machines may have different internal type dimensions, factors, and missing constructors, using union of exact raw X,Y rule wires (absent rule kernel zero). Each tree has one deterministic raw input and output pair; child output repetitions refer to same selected word. For each model j, root bilinear/multilinear operation K_r(v1,...,vm) is given in factored list form: tail vector h_m, step bilinear map L_{r,i}(v_i,h_i)→h_{i−1} with arbitrary finite bond dimensions, start linear map A_r h_0→parent type vector. TYP1 shared list matrix is one case; SEF1 arbitrary positive edge factor is scalar bond with child read A_slot·v times h, finish rule weight times (B_r,1). Scalar SYN2 trivial. Use rational arithmetic, signed kernels also allowed for structural algebra; probabilistic consequence requires original proper nonnegative conditional model.

Direct-sum type vector V(T)=(μ_A(T),μ_B(T)); pair operations blockwise (do NOT tensor cross-model hidden types). Root linear functional (p_A,−p_B). Let R be least vector subspace containing actual leaf vectors closed under all joint multilinear rules. It equals span of all actual tree vectors by induction and construction. Root weights equal on every tree iff functional vanishes on basis R. Difference on a new independent actual vector is a concrete labeled-tree witness (not automatically raw-law mismatch after marginalizing other trees or conditioning).

Naive closure evaluates all basis child tuples r^m. Instead for each fixed rule and current type basis C, build exact suffix-list span H_m=span(tail_A⊕tail_B), then
H_{i−1}=span{ (L^A_{r,i}(v^A,h^A), L^B_{r,i}(v^B,h^B)) : v∈basis(C), h∈basis(H_i) } .
By bilinearity, induction gives exactly span of all child-list images, not an approximation. Compress exact echelon basis at each bond, retaining an ACTUAL child tuple witness for each independent vector; no fictitious signed list witness, even though span uses signed combinations for proof. Apply joint start maps to basis H_0, add independent tree vectors with actual recipe child IDs. Repeat all rules until no type rank growth. At most k_A+k_B successful additions (and at most that many growth rounds plus one), each bond rank≤d_A,i+d_B,i, so per-slot pair candidates≤(k_A+k_B)(d_A,i+d_B,i), not exponential in arity for fixed bond sizes. Exact arithmetic/rank ops and bit growth charged; no polynomial bit-complexity claim, and arbitrary unfactored kernels might require exponentially large bond dimensions in first place. Witness tree can have enormous expanded size, so retain topological recipe DAG with actual child occurrences and literal-byte counts via additive rule counts. No raw reconstruction required for structural witness.

If every labeled tree weight agrees, pushforward to raw pair and sum finite derivations agrees, hence J/Z, availability, prefix and stopped conditional law. Common base/gate/capture/marker must be same separately. Conversely raw-law equality need not preserve each latent tree's weight, even with all positive terms (normalization and multiple derivations); structural test is sound but incomplete for raw law. No contradiction with undecidability. A tree mismatch doesn't authorize replacing/rejecting raw semantic law absent direct raw witness or stronger contract. Cap refusal unknown.

## Unknown positive rational input character: exact finite discovery
Stronger than exact same-tree equality up to known projective character. Seek χ(x)=∏_b λ_b^{count_b(x)}, each λ_b∈Q_{>0}, so for every labeled tree T,
F_A(T)=χ(input(T)) F_B(T).
Since X concatenates each child once, multiply each model B rule's start by χ(its literal input bytes); factored closure returns yes iff given χ satisfies all trees. If yes native J_A(x,E)=χ(x)J_B(x,E), partition Z_A=χ(x)Z_B, so exact conditional raw equality incl pending prefix/STOP, availability and same raw fallback. Characters may be nonunique (paired delimiters always cooccur), not a parameter-identification claim beyond actual equations.

Constructively discover unknown rational χ:
1. Maintain all positive rational solutions to actual count equations c_j, r_j. Start λ=1. Run exact factored tree closure with current candidate.
2. If full equality, done. If witness has exactly one zero model mass, no positive character possible. If both nonzero, actual original model B weight recovered by dividing scaled weight by χ(count vector of witness). Add equation ∏ λ_b^{c_b}=F_A/F_B. If infeasible over positive rationals, no rational character certificate (not necessarily raw inequality).
3. Each compatible mismatch increases rank of count rows. If new row c in rational span of previous rows, every positive solution has same character value on c (clear rational denominators and unique positive root), and current candidate already satisfies prior rows, so mismatch impossible for any solution. Otherwise rank increases by1. Hence ≤|Σ| compatible updates and ≤|Σ|+1 total structural closures. No guessed input horizon. Resource refusal may stop sooner.

Exact multiplicative equation solver needs NO prime factorization. Maintain particular positive rational λ0 and integer column matrix K such that ALL rational solutions are λ_i=λ0_i∏_j u_j^{K_ij}, arbitrary positive rational free u_j. Initially λ0=1,K=I. New row c gives integer b=cK, residual R=r/χ_{λ0}(c). If b=0 need R=1. Else use unimodular integer column transforms (extended Euclid) U with bU=(g,0,...,0), g=gcd(|b_j|)>0; each pair (a,d) update [[x,-d/g],[y,a/g]] with ax+dy=g, determinant1. Swap/negate pivot as needed. Reparameterize K'=KU, exact bijection of rational multiplicative free group (integer inverse). First new parameter must satisfy u_1^g=R. Positive rational root exists iff reduced numerator and denominator are both perfect gth integer powers (uniqueness from positivity and coprime fractions), exact integer root search. If exists, update λ0_i*=root^{K'_i1}; discard first column, retain all other free rational variables. Thus complete exact decision and witness for finite multiplicative system. Failed rational root could allow irrational positive character, explicitly no-rational scope. Integer kernel arithmetic, rational powers/roots, width and temporary cost separately charged; no cheap general factorization/lattice claim. Source counts may huge but recipe DAG stores their exact integer values with multiplicities.

## Useful approximate alternative under actual source distribution
Worst-case undecidability not impossibility of distributional verification. If X has common known proper source law μ (no invented prior), joint TV of μ(x)Q_A(y|x) and μ(x)Q_B(y|x) equals ∑ μ(x) TV(Q_A(.|x), Q_B(.|x)). For any finite explored set F and certified conditional intervals [l_x,u_x], exact bound
Σ_F μ l ≤ TV_joint ≤ Σ_F μ u +1−μ(F).
A genuine source tail certificate can make remainder arbitrarily small; no assumed fast enumeration, no claim for arbitrary queries. For pure finite native outputs with common base/gate, conditional TV when both available is g times native TV; if one unavailable, TV(native,B)=1−Σ_{native support} min(native mass,B mass), finite exact but may be expensive, or safe event bounds. This is a useful contract-specific alternative, not a way to make worst-case test complete.

KL/average raw NLL tail needs stronger envelope than TV. With common full-support B and Q_B≥η B (0<η≤1), Q_A=(1−g)B+gN_A, KL(Q_A||Q_B)≤log(1/η)+KL(Q_A||B)≤log(1/η)+g E_{N_A}[−log B(Y)]. If B lower mass c0 c1^{|Y|}, bound by constant + expected emitted length. Source tail alone insufficient if output length grows exponentially (earlier resource-moment constraints); need actual integrated tail expectation/cross-entropy certificate. No arbitrary epsilon; caller's law/error/resource contract determines admissible truncation, or unresolved.

## One necessary source-only cross-architecture control
{
  "checks": 7,
  "typed_cp_bytes": 306,
  "edge_cp_bytes": 163,
  "typed_type_lanes": 6,
  "edge_type_lanes": 3,
  "list_states": 11,
  "exact": {
    "status": "equal_tree_weights",
    "alphabet": [
      40,
      41,
      91,
      93,
      120,
      123,
      125
    ],
    "rounds": 2,
    "basis_rank": 6,
    "naive_tuple_evaluations": 358350,
    "work": {
      "pair_evaluations": 169,
      "scalar_ops": 545,
      "add": 384,
      "mul": 71,
      "div": 90,
      "power": 0,
      "rank_tests": 188,
      "peak_value_bits": 8,
      "peak_basis_rank": 6,
      "peak_list_witness_refs": 7
    },
    "term_wire_bytes": 22,
    "basis_scalar_wire_payload": 108
  },
  "character": {
    "status": "equal_character_tree_weights",
    "alphabet": [
      40,
      41,
      91,
      93,
      120,
      123,
      125
    ],
    "character": {
      "40": "1",
      "41": "1",
      "91": "1",
      "93": "1/3",
      "120": "1/2",
      "123": "1",
      "125": "1"
    },
    "trace": [
      {
        "status": "tree_mismatch",
        "rank": 1,
        "rounds": 0,
        "naive_tuple_evaluations": 0,
        "witness_wire_bytes": 6,
        "counts": [
          0,
          0,
          0,
          0,
          1,
          0,
          0
        ],
        "left": "1",
        "right": "2",
        "ratio": "1/2",
        "constraint": {
          "consistent": true,
          "dependent": false,
          "gcd": 1,
          "rational_root": "1/2"
        }
      },
      {
        "status": "tree_mismatch",
        "rank": 5,
        "rounds": 1,
        "naive_tuple_evaluations": 67,
        "witness_wire_bytes": 14,
        "counts": [
          0,
          0,
          1,
          1,
          3,
          0,
          0
        ],
        "left": "4",
        "right": "96",
        "ratio": "1/24",
        "constraint": {
          "consistent": true,
          "dependent": false,
          "gcd": 1,
          "rational_root": "1/3"
        }
      },
      {
        "status": "equal_tree_weights",
        "rank": 6,
        "rounds": 2,
        "naive_tuple_evaluations": 358350,
        "witness_wire_bytes": 22
      }
    ],
    "gauge": {
      "rank": 2,
      "kernel_dimension": 5,
      "equations": 2,
      "euclid_pairs": 1,
      "peak_kernel_bits": 1,
      "pivot_gcds": [
        1,
        1
      ]
    },
    "work": {
      "pair_evaluations": 192,
      "scalar_ops": 705,
      "add": 459,
      "mul": 101,
      "div": 131,
      "power": 14,
      "rank_tests": 221,
      "peak_value_bits": 8,
      "peak_basis_rank": 6,
      "peak_list_witness_refs": 7
    },
    "certificate": {
      "status": "equal_tree_weights",
      "alphabet": [
        40,
        41,
        91,
        93,
        120,
        123,
        125
      ],
      "rounds": 2,
      "basis_rank": 6,
      "naive_tuple_evaluations": 358350,
      "work": {
        "pair_evaluations": 192,
        "scalar_ops": 705,
        "add": 459,
        "mul": 101,
        "div": 131,
        "power": 14,
        "rank_tests": 221,
        "peak_value_bits": 8,
        "peak_basis_rank": 6,
        "peak_list_witness_refs": 7
      },
      "term_wire_bytes": 22,
      "basis_scalar_wire_payload": 108
    }
  },
  "negative": {
    "status": "no_rational_character",
    "reason": "dependent multiplicative equation",
    "trace": [
      {
        "status": "tree_mismatch",
        "rank": 1,
        "rounds": 0,
        "naive_tuple_evaluations": 0,
        "witness_wire_bytes": 6,
        "counts": [
          0,
          0,
          0,
          0,
          1,
          0,
          0
        ],
        "left": "1",
        "right": "4",
        "ratio": "1/4",
        "constraint": {
          "consistent": true,
          "dependent": false,
          "gcd": 1,
          "rational_root": "1/4"
        }
      },
      {
        "status": "tree_mismatch",
        "rank": 2,
        "rounds": 0,
        "naive_tuple_evaluations": 0,
        "witness_wire_bytes": 7,
        "counts": [
          0,
          0,
          0,
          0,
          1,
          0,
          0
        ],
        "left": "2",
        "right": "4",
        "ratio": "1/2",
        "constraint": {
          "consistent": false,
          "dependent": true,
          "residual": "2",
          "reason": "dependent multiplicative equation"
        }
      }
    ],
    "gauge": {
      "rank": 1,
      "kernel_dimension": 6,
      "equations": 1,
      "euclid_pairs": 0,
      "peak_kernel_bits": 1,
      "pivot_gcds": [
        1
      ]
    },
    "work": {
      "pair_evaluations": 0,
      "scalar_ops": 41,
      "add": 15,
      "mul": 4,
      "div": 15,
      "power": 7,
      "rank_tests": 3,
      "peak_value_bits": 5,
      "peak_basis_rank": 2,
      "peak_list_witness_refs": 0
    },
    "witness": {
      "status": "tree_mismatch",
      "tree": 1,
      "counts": [
        0,
        0,
        0,
        0,
        1,
        0,
        0
      ],
      "tree_nodes": 1,
      "left": "2",
      "right_scaled": "1",
      "alphabet": [
        40,
        41,
        91,
        93,
        120,
        123,
        125
      ],
      "rounds": 0,
      "basis_rank": 2,
      "naive_tuple_evaluations": 0,
      "work": {
        "pair_evaluations": 0,
        "scalar_ops": 36,
        "add": 15,
        "mul": 4,
        "div": 12,
        "power": 5,
        "rank_tests": 3,
        "peak_value_bits": 5,
        "peak_basis_rank": 2,
        "peak_list_witness_refs": 0
      },
      "term_wire_bytes": 7
    }
  },
  "seconds": 0.03451681000296958
}
- Same earlier constructed six-rule synchronous grammar, actual arbitrary binary SYG relation compiled into two distinct TYP1 list-state and SEF1 edge factor architectures. Full offered CP306 vs163B, type lanes6 vs3, TYP1 list states11. Exact all-labeled-tree weights certified, not merely previous finite words. Basis rank6,2 closure rounds,169 actual list image pairs/545 rational scalar ops, peak normalized value8bits, vs358350 naive exhaustive child-basis tuple count under same closure rank snapshots (named combinatorial comparison, not wall ratio/strongest general runtime). Witness basis term DAG22B, scalar message payload108B excluding rule bank/metadata; no full independent certificate reader claim.
- Actual unknown input-byte character recovered with TWO mismatch count constraints then exact closure; 7 possible byte scales, rank2, residual free dimension5; correct paired delimiter scale may attach to either byte. Full discovered gauge path192 pairs/705 rational operations, exact no ambiguity retest. Modified one leaf rule weight gives dependent count contradiction (same raw input x, incompatible ratios1/4 vs1/2); proof no positive rational character, not automatically all raw non-equivalence. Gcd/perfect root yes/no arithmetic branch and cap refusal checked. Seven necessary exact assertions, total .035s source-only Python. No data/GPU/speed or empirical learning claim.
- Work caps named pairs/scalar ops/normalized value widths; integer gcd/root scratch, arithmetic cross-products, Python objects and actual host memory not hard bounded. Character power precheck conservative. Full source CP unchanged, no Git writes.

Source typed_tree_equivalence.py, typed_tree_character.py, typed_tree_control.py; prior typed_interface_*, edge_interface_* and root phase75 source classes. No raw/old actual CP read. 
