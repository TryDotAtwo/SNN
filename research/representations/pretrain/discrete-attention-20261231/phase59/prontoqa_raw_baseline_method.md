# Raw supervised answer controls (TRAIN only; no heldout)
The frame envelope is strict base64, decoded before every feature, label and
cost. The original transport-only run (429696 ASCII transport bytes, versus
320299 decoded source/query bytes) was identified by independent critic and
excluded. The corrected source and aggregate reports are the reference.
No labels were used to choose input admission, no generator proof/CoT exposed.
Three independent direct models: RAL1 exact discrete byte uni/pair count and
presence log-odds; RSS1 arbitrary nonempty byte substring predicate decision
tree; RCF1 cross-field raw equality, all query lengths and observed threshold
orders for matching occurrence summaries. Models have finite observed label
support, with OOV zero probability; compare only on same known end labels.
All pay actual wire of labels and all predictive parameters. RSS1 and RCF1
also evaluate continuous unconstrained two-row likelihood upper with *lower*
physical row fee; a negative upper safely excludes every offered single
predicate in that wire, not all joint predicates, all encodings or graph logic.
No new heldout until independently frozen qualifying model. Actual elapsed
root controls 5.624+4.292+0.813+8.257 seconds, plus transport diagnostic cost
and ordinary development; CPU, no paid GPU.

Prior-art and design constraint (primary sources):
- Pasupat & Liang, ACL 2016, DOI 10.18653/v1/P16-1003,
  https://aclanthology.org/P16-1003/: denotation-consistent programs can be
  spurious; alternative worlds with independent denotations can distinguish
  them. Our raw binary labels alone do not identify semantics.
- Wang, Titov & Lapata, EMNLP 2019, DOI 10.18653/v1/D19-1391,
  https://aclanthology.org/D19-1391/: latent structured alignments and abstract
  programs, with differential dynamic programming, address the same recurring
  spuriousness/search problem. Our distinction is physically priced discrete
  all-use changes over raw byte spans, not invention of weak supervision.
- Goldman et al., ACL 2018, https://aclanthology.org/P18-1168/: abstraction
  across lexical items improves weakly supervised binary reasoning, but uses
  lexical rules. No such task-specific rules supplied here.
- Saparov & He, https://arxiv.org/abs/2210.01240: PrOntoQA probes chain-of-thought
  using generated first-order worlds. Our training contract only exposes
  opaque end answers and raw text; cannot identify internal proof traces.

Implication for any future frozen assessment: score independent longer-hop
cases and lexical/structural controls, and if a scientifically adequate paid
train model exists, use separately preregistered paired worlds with
independently supplied gold denotations to assess invariance. Do not train on
such test worlds; do not treat a single marginal answer score as proof of
learned intended semantics. No new data generated for this note.
