# Native exact factor execution of frozen CMG1

## Scope and decision

Independent implementation of the training worker's **actual frozen 26-byte** proper raw macro model. No source corpus, heldout, reserve, training, quality metric, or GPU was accessed. The sole question is semantic preservation and complete execution price. Prior Python streaming reference is reused, not reimplemented as a competitor. The C++ kernel uses GMP exact positive integers and the declared PPM1 physical arena semantics; the consumer requests either a scalar probability, all 256 probabilities, exact greedy byte, or sampling. The wrapper falls back to the original exact reference when checked native preparation/execution refuses and can replay the previously committed raw history. Unsupported operations/trusted ABI failures are not silently approximated.

The model hex is `50504d310402003400434d473101170120040100010101020101`, SHA256 `bf1c2309234523450670d4178c81f17dab74661ec74a846a985b68e1108b876f`. PPM order 4, arena cap 3,407,874 records; CMG1 gate 1/256, observed suffix one space, uniform nonempty length 1..23; instructions ref0/ref1/ref2/ref1. General implemented CMG1 ABI supports arbitrary ordered first/repeated references, registered unary reverse, any canonical suffix/gate/limit within checked U32 structural limits. Base-only wire also valid. This is execution of learned structure, not learned fresh operations or large-model pretraining.

## Algebra: factor by causally observed launch

For any positive raw byte distribution B_h, shared by every ordinary and first-binding byte, divide the unnormalized prefix law by the product of actual B_h probabilities. A pending local macro path has relative factor 1 at a first-binding emission and q/p at a matching deterministic emission if B_h(y)=p/q, otherwise 0. All observations update the single adaptive base; latent execution never changes that observed history. Thus the ratio transform is common to all paths, not local normalization.

A first binding at age k<M is represented by one integer coefficient c (per remaining **total-length** choice), local denominator D, rather than M-k separate remaining-length records. Its pending mass is c(M-k)/D. After observing the next byte:
- if k+1<M, the still-unresolved lengths carry the same coefficient at age k+1;
- exactly one length terminates, with coefficient c;
- the first-binder's observed value is exactly the last k+1 raw bytes, needed only when an instruction later refers to the handle;
- the next first binding divides its entering mass by M. A known reference/reverse emits its exact next byte.
Each unresolved length choice shares the same observed string and live environment; this grouping is exact. Liveness erases dead bound values at instruction boundaries. A local key is (instruction, age or deterministic offset, live values). Equal keys within a launch merge by ordinary addition. Different launches are intentionally not merged; the physical count can exceed a globally normalized reference.

In a local transition let p=q=1 if no certain state exists, else use the exact base fraction p/q. Multiply the local denominator by pM. Random successors multiply their coefficient by pM; matching certain successors multiply by qM. When entering another random first binding, the extra factor M is exactly divisible. Separate completed mass a from pending keys, take the GCD with D and every coefficient, and cancel. This computes a complete relative arrival fraction a/D and exact pending relative measure. No unobserved string is instantiated.

The global representation stores positive boundary integer N and one start coefficient w_l for each live launch, all under a common projective gauge. Local arrival/pending measures retain separate reduced local denominators. At a gate with ticket g, multiply old start coefficients by 256, send ordinary N(256-g) to the next boundary, and add a new launch with weight Ng. Without a gate the ordinary weight is N and nothing is multiplied. New first binding starts with relative mass 1, distributed over lengths. After the observed byte, choose L as LCM of all nonzero arrival denominators. The next boundary is

`N' = L*ordinary + sum_l w_l * a_l * (L/D_l)`.

Multiply surviving start coefficients by L; take a common GCD with N'. This preserves all relative masses exactly. The complete law is unchanged, including strict-prefix censoring: unfinished paths stay as positive pending constituents. An instruction is bounded to M bytes, so H=M*m bounds every macro's entire length and the number of simultaneously live launch times. For K lexical bindings each launch has at most M^K explicit length assignments; lazy grouping can only coalesce them. This is not a polynomial guarantee. Local integer width only spans at most H observations (plus multiplicity under exact merges); global start weights may continue growing with the observed stream. Both are measured separately.

Before a byte, a new gated first binding and the ordinary branch both emit B_h; their split need not be materialized for readout. With local denominators aligned once, let A be total boundary+random pending mass and C_y the certain mass emitting y. Then

`P(y|h) = (A*B_h(y)+C_y)/(A+sum_z C_z)`.

A is strictly positive for the valid gate <1 and positive B. Consequently the exact greedy candidate union is the tie-minimal B-mode and all nonzero C support. An excluded byte has C=0 and cannot beat the B-mode (even if that mode is boosted). Native full vector provides a common exact denominator and 256 integer numerators; scalar query and commit have the same law. The wrapper supplies exact sampling by a common integer draw. Equal maxima prefer lowest byte.

The native PPM reverse-context trie uses 12-byte integer arena records, and allocates exactly the same two context records or one count record as the reference, in the same observed order. At count-cap saturation it drops the corresponding additions; full exclusion removes bytes represented at higher orders. Every byte retains positive mass and the computed all-byte integer numerator sum is checked. Native counters refuse checked U32 overflow instead of changing probabilities. C ABI used through its wrapper, legal byte arguments only (the direct cmg_prob ABI trusts the caller). Cap is a limit on local/committed pending key records, not allocator RSS or integer bits. Native failure during mutation discards native state; exact fallback reconstructs from committed wrapper history before feeding the new byte. Fallback can itself refuse under its explicit cap; no guessed result. C++ arbitrary process failure or hardware failure is not promised recoverable.

## Reproducible source and controls

Restore these notes as `cmg_factor.cpp`, `cmg_factor.py`, `cmg_factor_check.py`, `cmg_factor_bench.py`: matching `pretrain_experiments_cmg_factor{,_check,_bench}_20261231.*`. Training's exact dependencies restore as `causal_macro_deploy.py`, `causal_macro_natural.py`, `raw_macro_core.py`, `raw_macro_fit.py`, `expert_dyadic.py` from its own frozen source notes.
Build: `g++ -O3 -std=c++17 -shared -fPIC cmg_factor.cpp -o cmg_factor_kernel.so -lgmpxx -lgmp`. SHA256 of C++ `91dd5fb4d92355789ebdaf1455c92f5323e9e07fbc46e12500dc3c0130553830`; built shared library 81,320 bytes, SHA256 `f23a77e22cdcca06543f5e7710464f05a49172eac7e0461962919a54914993a4`, identical from original build and separately timed same-source rebuild. Dynamic GMP/stdlib dependencies and Python reference remain deployment prerequisites; 26B is checkpoint size, not full installed footprint.

Controls: 12 generic program/grammar/arena cases, plus base-only all-byte exclusion, total 149,504 exact byte-law cells, 2,293 scalar calls, 584 exact greedy/teacher commits, 78 exact sampled commits. Ref/reverse, repeated binding, gates 1/127/53/255, empty or nonempty suffix, M1–4, orders 0–4, tiny arena/drop and full alphabet. Cap=1 forces fallback and exact replay; refusal without fallback delivers no committed byte. Actual frozen M23 checkpoint separately matched 5 complete 256-cell vectors and 19 observed probabilities on constructed prefix, followed by 40 identical unrestricted greedy commits.

## Complete measured price (one CPU cloud run)

Identical constructed 19-byte prefix and 40 generated bytes, same exact output SHA256 `7b5d3493944b1e4715f78a03d4426b7687b06b8020a6c7b8768d54165221c881`. No target answer. Independent fresh Python processes, reference first then native; common source/reference dependencies imported by both. Consumer prefill needs only commit, no exported probability (reference observe returns its score, no serialization; native consume does not cross the ABI with a score). Greedy commits are complete for both.

| Stage | Reference | Native |
|---|---:|---:|
| Decoder initialization | .000309 s | .005173 s |
| Causal prefill | .231524 s | .001628 s |
| 40-byte greedy/generation plus each commit | 3.877021 s | .258717 s |
| Useful subtotal | 4.108854 s | .265518 s |
| Fresh process wall incl imports and initialization | 4.482981 s | .613481 s |
| Peak process RSS | 31,960 KiB | 27,172 KiB |

Native useful ratio 15.47x; fresh-process binary reuse ratio 7.31x. Separate exact same-source rebuild took 3.442336 s, compiler peak 174,268 KiB. Thus full new-build plus process wall 4.055818 s vs 4.482981 s: only 1.105x in this run, no robust cold claim. Compilation cost is amortizable only with actual reuse. CPU, not GPU; no natural sequence throughput claim. Test/proof verification, initial exploratory run, and separate rebuild are research costs distinct from one hypothetical deployment; no hiding them by calling all experiments one cold request. One non-random fixed constructed prefix/horizon, not statistical latency.

Native used 200 PPM records, resident PPM capacity 3,072 B, dropped 0; maximum logical arena 40,894,488 B if full. Reference used 200 records and 58 context rows. Native peak 21 independent launch times and 11,372 local keys; reference peak 6,740 prepared/6,737 normalized posterior keys. Native peak individual local coefficient 24 bits, local denominator 29 bits, global coefficient 320 bits, peak live key string payload 143,862 B, peak coefficient bit payload lower bound 23,008 B, raw capacity 64 B plus wrapper history 59 B used. These payload counters exclude hash/vector/node headers, GMP capacity, old/new transition tables and other temporaries; measured whole-process peak RSS includes them under this workload, not hard cap or a general memory claim. 226,439 local transition visits, 18,817 exact within-launch merges, 40 readouts and 240 native candidate score cells. The base still computes all 256 integer numerators for greediness.

Native separate-launch representation is a useful arithmetic/runtime option despite larger logical state count; it does not universally dominate global merge. Decision: preserve reference fallback and actual native kernel, favor binary reuse; no further micro-tuning or GPU extrapolation before a new materially different task or an authorized natural panel. Full aggregate and exact control details in `pretrain_experiments_cmg_factor_result_20261231.json`.

Sources: model and exact PPM-C semantics from training worker's existing frozen causal_macro_deploy & associated actual model report; native implementation reuses established exact exclusion/record allocation and projective positive renewal ideas, not a priority claim.
