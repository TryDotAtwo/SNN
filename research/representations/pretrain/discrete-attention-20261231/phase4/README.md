# Exact joint discrete fitting, symmetry-complete controls and memory frontier

This package continues the search for a raw, transferable low-bit language model. All empirical evaluations here are small CPU controls, not performance or quality claims about large language models.

- [Generic joint fitting](joint_gate_structure.md): exact optimization of two coupled discrete gate/operation tables is NP-hard in the general binary degree-two case, with a constructive signed-parity/min-cut exact backend where its structural contract holds. Exact checker included.
- [Actual joint birth](joint_birth.md) and [certified byte-cost optimizer](joint_certified.md): the same observed CLUTRR raw event graph has a nontrivial optimum before padding. Exact rational search certificates show that its 111.7909-bit likelihood gain does not pay its 112-bit standalone rounded module in the declared fixed-source family. The absent module wins, with the mandatory OFF-byte comparator separately distinguished.
- [General memory capacity](query_memory_frontier.md): finite-state log-loss lower bound for arbitrary subset retrieval, including correlated sources via conditional entropy increments. Exact workload-aware allocation for independent uniform bit fields, with no special arithmetic or encoder advantage possible under that contract. This does not assume natural language is independent.
- [Causal retriever verification](watch_verifier.md): semantic proofs and finite data-independent orbit checks show the actual trained bank programs reduce to a guarded previous span or delayed last successor. [Compiled retriever](retriever_compiler.py) preserves source semantics with a general fallback; no general speed extrapolation. [Symmetry-complete window control](orbit_source.md) improves the old weak no-bank comparator. The actual bank does not add train likelihood to that restricted optimal window table on the synthetic factor fronts, but does on CLUTRR. This is not proof of reasoning.
- [Learned raw segment gates](segment_gates.md): conditional sparse factorization and exact replay of proper segment scoring. Positive train text likelihood gains with learned gates; no demonstrated multi-hop retrieval or heldout improvement.
- [Matched portable-size ordinary causal Transformer](nnref.md): one raw training pass, 4,064 parameters, 16,484 bytes, compared with the existing P-word model. Better raw bpb on both previously spent sizes but fails systematic choice. This is a same-wire-ceiling, not equal-FLOP or converged-class comparison.
- [Free generation and termination](pstring_accept.md): exact legal-stem/termination/correct-choice decomposition, showing that improving only termination cannot solve the larger-size distribution. [Learned expert probability tree](treepool.md) has normalized output and an exact fixed-family node factorization; its second component costs more than the entire training-loss budget and does not improve raw correct answer mass. No further pooling sweeps.

## Reproduction

Use Python 3 (NumPy, and autograd==1.8.0 for training the ordinary Transformer) and Node.js. The checkpoint JSON files hold the fitted aggregate parameters, not private training text. Data reconstruction and train/development contracts are in the previous packages; do not repeatedly open a sealed final.

```sh
export PYTHONPATH=../phase3:../phase2:../next/raw_lm:../next/clutrr:${PYTHONPATH}
node joint_gate_structure.mjs
node query_memory_frontier.mjs
python joint_birth_brute.py
python test_segment_gates.py
python watch_verifier.py
# Supply the same authorized train docs in {"docs_base64":[...]} format:
python joint_birth_train.py TRAIN_DOCS.json
python joint_certified.py TRAIN_DOCS.json
```

`segment_gates_bench.gated(path,heads)` and `orbit_source_bench.orbtrain(path,heads)` use the earlier matched background and causal retrieval helpers; the input path is supplied by the caller. Source head structures and output reports are included, with train source generation as in ../phase3. Decode the Base64 `blob` fields of the portable checkpoint JSON files into binary before passing them to the Transformer, P-word and treepool APIs. The two expert references require both blobs; the extra byte/compute cost is not omitted. Previously used synthetic development only, no final/test data.

Next decision: genuinely learn a causal memory operation and parser whose semantics commute with names and size, including raw spelling/termination; compare against stronger controls under actual total price. No GPU claim or rental without a decision-changing quality/compute bottleneck.
