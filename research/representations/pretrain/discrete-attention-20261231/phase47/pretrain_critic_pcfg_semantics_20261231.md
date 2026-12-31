# All-legal-input semantic equivalence of the frozen PCFG model

Independent critic, post-freeze verification only, 31 December 2026. No TRAIN or TEST corpus body accessed by the critic, no model edit/refit, no extra heldout evaluation. The following theorem concerns the **actual** frozen NGP1 SHA256 7b41586bf4e399d9937b7bbd51e896896ce665311c0e5fd30227d9273b419dcb. The 11,333/11,333 official productivity result was separately frozen and verified before this semantic audit. This is a deterministic symbolic benchmark result, not a raw-text stochastic language model or unrestricted natural-language reasoning.

## Specification and independent finite certificate

The official productivity README in am-i-compositional commit 4f75bdd78889150dd78e90bbb7ddec840204c159 links the publisher's generation repository. The latter's pinned commit 99098bd97150671003de60526d884d7c24949944 has exact operations:
- [tasks/default.py](https://github.com/MathijsMul/pcfg-set/blob/99098bd97150671003de60526d884d7c24949944/tasks/default.py), SHA blob 02db3713e8186b3356729b358e8e13b24a1b3419.
- [generate.py](https://github.com/MathijsMul/pcfg-set/blob/99098bd97150671003de60526d884d7c24949944/generate.py), SHA blob e99077d7101f346dbb4153ed3b3041109bbcda15.
- [Productivity protocol](https://github.com/i-machine-think/am-i-compositional/blob/4f75bdd78889150dd78e90bbb7ddec840204c159/data/pcfgset/productivity/README.md).
- [Paper](https://jair.org/index.php/jair/article/view/11674): Hupkes, Dankers, Mul, Bruni, JAIR 67 (2020), 757–795.

Their unbracketed serialization generates an expression E ::= w | u E | b E , E, with w a nonempty contiguous sequence of mobile symbols, unary op u in {copy, reverse, shift, echo, swap_first_last, repeat}, binary op b in {append,prepend,remove_first,remove_second}. The generator defaults to leaf lengths 2–5; the theorem below even allows any positive leaf length. Let A be the fixed 520 mobile tokens A1–Z20, disjoint from the 10 function tokens and comma. A word leaf consumes the maximal consecutive run of mobile tokens; recursive prefix parsing with the required binary separator is unique. The original generator starts with a function; allowing leaf roots is harmless.

Independent script `pretrain_critic_pcfg_semantics_20261231.py` reads only the actual checkpoint using the frozen verified CP reader, asserts the SHA, fixed/mobile concrete vocabulary exactly equals this alphabet and operator set, verifies all 12 ordered rule source and slice descriptors, then parses and evaluates **every** retained canonical dictionary key by an independent deterministic publisher-semantics parser and compares its full output. Actual executed output:
`{'checkpoint_sha256': '7b41586bf4e399d9937b7bbd51e896896ce665311c0e5fd30227d9273b419dcb', 'rules_exact': 12, 'literal_pairs_exact': 47369, 'minimum_literal_leaf_length': 2, 'publisher_mobile_alphabet': 520, 'fixed_symbols': 11}`
Command elapsed 3.156 s in shared CPU cloud, including checkpoint parse and verification. No raw Train/Test read, no CP modification. All 47,369 keys legal, exact, and prefix-balanced. These are finite *checkpoint* verification costs, not another data evaluation. This proof uses the linked publisher source as specification; publisher semantics were not supplied to the original fitter.

## Rule identities

The actual ordered source/output templates are:
1. repeat prepend X , Y -> Y X Y X.
2. remove_first X Y , Z -> Z.
3. swap_first_last X -> X[n-1:n] X[1:n-1] X[0:1].
4. reverse X -> reverse(X).
5. copy X -> X.
6. shift X -> X[1:n] X[0:1].
7. echo X -> X X[n-1:n].
8. repeat X -> X X.
9. remove_first X , Y -> Y.
10. remove_second X , Y -> X.
11. prepend X , Y -> Y X.
12. append X , Y -> X Y.

Here X,Y,Z on the source are nonempty raw spans decoded recursively, not single token variables, and on the right their decoded child words. The slice endpoints are the actual affine start/end-offset descriptors of SLB1, not approximated examples. Each primitive identity equals the publisher's list operation for any nonempty child word, including singleton: the publisher's swap_first_last explicitly emits both last and first, so at length one it duplicates that symbol, exactly as this template does. All functions preserve nonempty result for nonempty arguments. Empty inputs are out of contract.

The special rule 1 is the true repeat-after-prepend composition if the correct two children are found. Rule 2 is potentially unsafe as a recognizer: it permits two adjacent recursively decodable spans before the separator, whereas the official grammar has exactly one child there. Hence cannot simply claim the learned grammar recognizes exactly the publisher language. We must prove it cannot choose a wrong root separator on legal input.

## Prefix-balance separator theorem

For a raw token string s define d(s)=# binary function tokens minus # commas. "Balanced" means every prefix has d>=0 and full string d=0.

Lemma 1 (all successful derivations are balanced, even on malformed strings). By induction on raw length: each retained literal key was independently checked balanced; every copy leaf is balanced (only mobile atoms); ordinary unary prefixes have zero change and binary roots give +1, balanced child, comma -1, balanced child. Rule 1 has unary repeat prefix followed by binary prepend, hence same argument. Rule 2 has binary root +1, two concatenated balanced child spans, comma -1, then balanced third span. Every successful recursive child is shorter, and rebasing only mobile symbols changes no counts. Therefore every successful derivation has the stated invariant.

Lemma 2 (unique eligible binary comma in legal raw expression). Consider a legal publisher binary root b E1 , E2. Its official children are balanced. Let a candidate rule split the suffix after b into W , V, where W is either one successfully decoded span or a concatenation of two successfully decoded spans (rule 2). By Lemma 1 W is balanced. A candidate comma *inside E1* has d of the preceding E1 prefix at least 1: the comma subtracts one and every prefix of E1 is nonnegative. Thus W could not have total d=0. For a candidate comma *after the true outer comma*, W would include the prefix E1 , with d=-1, contradicting prefix nonnegativity. Therefore the candidate comma must be the unique true outer comma. The result also applies to repeat prepend with the fixed two-token root prefix removed.

Theorem. For every finite legal expression over the known vocabulary with nonempty mobile leaves, the abstract frozen decoder (exact arithmetic, sufficient time/stack/memory) returns exactly the publisher semantics. Prove by strong induction on input length.
- If the canonical input matches a retained literal, its independent parser check gives exact semantics; local-to-global rebasing preserves all operations since they are equivariant copying/reordering of mobile atoms. If an all-mobile word, copy is exact.
- For unary root, regular rule's sole child is the entire proper remaining expression, so succeeds by induction. The only earlier special unary case is repeat prepend: Lemma 2 gives the true prepend children if it succeeds and then its output is exact composition.
- For binary root, Lemma 2 says every successful candidate of the matching source rule(s) uses the true separator. Regular rule on the two proper legal children succeeds by induction. The earlier composite remove_first candidate, if it succeeds, has true E2 as Z; its possibly malformed or arbitrary split of E1 into X Y is ignored by the output, so it returns exact E2. All successful rule outputs are therefore equal to the publisher's result, independent of first-match order. No rule for a different root op can match.
- A matching direct dictionary output, if earlier than rules, is exact by the finite certificate. The all-mobile base and 12 rules close the recursion; all source variable spans are nonempty and strictly shorter. Thus no valid input abstains and the output is exact, modulo execution resource refusal.

This completely certifies the learned operator semantics and legal-input composition for arbitrary finite depth and positive leaf length in this declared grammar, not just the official 1–8→9–35 function split. It does **not** guarantee rejection of malformed strings, unseen alphabet handling, all PCFG variants/exceptions, arbitrary function grammar induction, runtime polynomial complexity, Python recursion/resource safety at unlimited depth, general language understanding, or speed at the same quality on other models. No TEST examples were examined for this proof. The abstract deterministic function can be compiled to a direct grammar parser on the verified legal domain, but such a new compiled backend would require its own code and cost audit and is not the previously measured evaluator.

## Empirical freeze (separate)

Independently checked all 21 entries of `pcfg_recovered_fit/FROZEN.sha256` before and after the only official TEST, manifest SHA ad7cc4dd019bccafa707d11542610ab9d899e9636e0052ad9d5e9a28a882e81f. Actual frozen aggregate 81,010 TRAIN raw / 63,495 canonical all exact, 12 rules + 47,369 explicit literals. Model 2,824,904 B vs orbit+copy 3,519,893 B; best actual ordinary codec with codec byte 489,145 vs 583,297 B. Earlier interrupted up to ~11 min wall with exact CPU unknown, recovery menu 10.812 s, accepted stage 164.373 s, final verification 20.135 s; do not hide sunk cost. Official TEST all 11,333 unique raw AND canonical, zero TRAIN overlap and zero OOV; learned model 11,333 exact, nearest 232 exact/10,367 wrong/734 none, all literal/copy dictionaries no derivation and raw mobile copy all wrong. Semantic comparison 26.02155 s with 174,595 emitted symbols and max736; nearest 58.16291 s including prep; overall eval process RSS 695,988 KiB. No raw target used in decoder, no statistical confidence extrapolation.