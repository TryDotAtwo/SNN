# BRM1 conventional byte recurrent-memory comparator (source-only, Jan 1 MSK)

## Decision and primary literature

The all20 bAbI result is negative for the learned small keyed-text operation architecture against much stronger conventional retrieval and MemN2N; no extra QA template. Root has chosen next ordinary raw-language PST1 source experiment. A fixed-window Transformer alone is not the strongest relevant comparator for a remote-prefix mechanism: it cannot retain history outside its chosen window by construction. Use a conventional gradient-trained two-layer tied LSTM (root's explicit comparison contract) with persistent recurrent state and optionally the independently source-calibrated continuous neural cache of Grave, Joulin, Usunier. No preselected answer, task label, syntax, tokenizer, or new model architecture search.

Primary sources inspected, not numerical claims about BRM1:
- Grave, Joulin, Usunier, [Improving Neural Language Models with a Continuous Cache (ICLR 2017)](https://arxiv.org/pdf/1612.04426), §3 and §5.1: store prior hidden representation with its actual next token, similarity-weighted normalized retrieval, linear interpolation with vocabulary law, hyperparameters chosen on validation after ordinary recurrent training. Their word-level results/cost are **not** our byte-level equal-resource result.
- Merity, Keskar, Socher, [Regularizing and Optimizing LSTM Language Models (ICLR 2018)](https://arxiv.org/abs/1708.02182), §§5–7, Table 2: tied LSTM + cache is strong; their broader AWD regularization/ASGD substantially matters. Their model is much larger, word-level and differently trained. BRM1 is not a reproduction or an optimum over gradient training; no claim that tiny two-layer AdamW is the strongest published neural architecture.
- Dai et al., [Transformer-XL (ACL 2019)](https://arxiv.org/abs/1901.02860) is another established memory-capable alternative. Its segment recurrence differs from a finite-window BTM1. It requires a different training/evaluation implementation and resource search. The LSTM+cache is the minimal meaningful standard memory-capable comparator under root's current actual small-model/source wall. A further experiment on larger gradient architectures is warranted if it may materially change the quality/cost frontier, not by default.

Alternative no extra cache: plain stateful two-layer LSTM already enables context beyond a BPTT truncation. If time/complete source calibration panel/workspace insufficient, preserve actual complete full-source LSTM with lambda=0. Do not waste full-source CP for failed optional cache or pretend nonindependent in-sample tuning is unseen evidence. Root declares actual code cap, AS, one seed, threads/batch/truncation/epochs and optional split time/bytes from existing resource/prior comparator geometry. No invented timings, success probabilities or magic source size. More gradient epochs, widths, regularization and architectures remain unresolved. No raw/source/heldout opened by child, no runtime control; syntax parsed only and independent source/math critic PASS.

## Portable physical model and causal law

BRM1 has actual binary header (ASCII BRM1, little-endian uint32 width d, uint8 layers=2, uint64 K, binary64 theta and lambda), then ordered actual FP16 tensor bytes decoded to float32. No external pretrained representation or tokenizer. Embedding 257*d including BOS, decoder ties first 256 embeddings with separate 256 bias, two equal-width LSTM layers each 8*d^2 weights and 8*d biases: P(d)=16*d^2+273*d+256 learned scalars, actual code 33+2P(d) bytes. Widest positive integer d within caller's actual CP cap; no arbitrary device alignment. Header fixed size including inactive cache (K=theta=lambda=0); all candidate cache choices same actual code length. Source writer checks every committed weight finite in actual FP16 conversion and final decoder/re-encoder equality. Resource refusal explicitly retained base non-admission until verified. CPU model PyTorch plain LSTM, variance-scaled embeddings, AdamW defaults as prior conventional BTM control, no hidden width/seed sweep or claim published AWD recipe.

Consider byte y_t at causal history y_0,...,y_{t-1}. Unidirectional recurrent output h_t obtained by processing BOS at t=0 or previous observed y_{t-1}, with carried hidden/cell state. Let B_t(y)=softmax(logits(h_t)) positive for all 256 when finite. Store pair (h_j,y_j) **only after observing y_j**. At time t cache I_t={j:max(0,t-K)<=j<t}; when nonempty
\[
C_t(y)=\frac{\sum_{j\in I_t}1[y_j=y]\exp(\theta h_t^\top h_j)}{\sum_{j\in I_t}\exp(\theta h_t^\top h_j)},\qquad
p_t(y)=(1-\lambda)B_t(y)+\lambda C_t(y)
\]
with finite theta>=0, 0<=lambda<1 and actual positive reserve (binary64 lambda<1), otherwise p_t=B_t. Proper since C_t sums 1; p_t strictly positive. Theta=0 gives count cache. K=0 or lambda=0 uses canonical no-cache CP. This is a proper ideal real softmax/dot law of finite deployed weights/state, actual FP32 recurrent execution and FP64 stable log calculations are **numerical** (not exact real/interval/cross-hardware-identical). Reject nonfinite law. Log mixtures prevent artificial zero from tiny positive base. Numerical logp range projection to <=0 preserves theoretical bound; no certified strict FP inference claim. State updates from actual preceding bytes only, no adaptation of model parameters after freeze.

State at deployment: 2 layers × hidden/cell × d float32 =16d bytes plus bounded last token and actual cache pairs (4d+8)K bytes if all slots occupied (float32 activation + int64 label). Actual memory peak and duplicated/tensor scratch/full physical checkpoint and library runtime measured separately; not a claim actual RSS equals logical state. No full raw tape retained by reader. Actual full/suffix assay raw file is externally read and charged. Reader.log_law online predicts before observed byte, caches preview without mutating committed state, commits actual y and next recurrent state on observe. Reader.observe returns natural-log target probability (numerical), Reader.greedy numerical argmax only. No exact sampler claim.

## Full-source gradient fit and independent source cache selection

Complete-document offsets/actual raw SHA verified. One explicit seed fixed in root's comparison contract, not chosen by source likelihood/heldout. Document ordering is deterministic seed/epoch/hash rank. Batch independent causal lanes, no state between documents; inputs at target t are BOS/previous byte, all targets in original doc order. Truncated BPTT carries actual recurrent values between chunks and detaches gradient graph, standard approximation (states computed under previous optimizer versions, not full differentiable re-evaluation of frozen model); no artificial model reset at every truncation. Padding target mask, finished-lane state discarded before next doc, unfinished lanes have full chunk length so do not inherit padding. Every successful complete epoch exposes each nonempty source document/byte once. Actual padded model input count, gradient steps, source online FP loss, partial exposure and wall/RSS recorded. Commit each fully completed epoch's physical CP, never select a partial epoch omitting source targets. Source objective ordinary byte CE, not discrete paid edit lower-bound certificate.

Full-source fit first, max complete epochs from declared wall/exposure budget. Optional cache selection gets independently declared time budget and complete-document byte panel cap. Group source exact-document duplicate hashes and deterministically hash rank groups (fixed seed); include full ranked groups until next exceeds panel cap or would leave no nonempty train source. No cherry-picking a shorter document after failed next group. Split model from scratch same architecture/init seed/optimizer/truncation/actual completed full epoch count, excludes complete panel documents. Independently decoded FP16 split model evaluates only its excluded panel to choose cache hyperparameters. Full-source model is already fitted with identical predeclared gradient recipe, unaffected by cache choice, so no redundant second full refit necessary. Selected K/theta/lambda applied only in full model's physical header, weights unchanged; transfer from split to full model not assumed equal source gain. Full source exposures plus split exposures and all selection costs charged. If split training incomplete or no panel fits, lambda=0. Partial finite cache menu may retain best **completed** numerically improving candidate, remaining offers explicit unresolved. No unseen validation used; source calibrating panel is independent of split weights, not population confidence, and not the official validation/test set.

Kmax=min(max complete source doc length minus one, retained cache byte contract // (4d+8)); offer dyadic capacities up to actual Kmax plus actual prior unroll scale and endpoint Kmax. This is finite source/resource menu, unoffered lengths unresolved, not claim best K for unseen extra-long articles. Theta=0 and conventional unit/scaled dot; start 1/(2d) (LSTM hidden output each coordinate in [-1,1], full possible similarity spread 2d, hence max log-weight spread 1), double while theta*2d within binary64 normal exponential range. This is a representation/numerical-derived proposal only, not safe exclusion of larger/smaller temperatures. For each K,theta positive cache law, calibration log gain over B:
\[
G(\lambda)=\sum_t\log\big((1-\lambda)+\lambda q_t/p_t\big),\qquad
G''(\lambda)=-\sum_t\frac{(q_t/p_t-1)^2}{((1-\lambda)+\lambda q_t/p_t)^2}\le0.
\]
Actual finite binary64 lambda line search uses stable derivative sign and ordered positive floating bit patterns (not arbitrary iteration count), compares numerical gain evaluations and lambda=0. This is FP numerical source selection, no rigorous continuous optimum or certificate; no fabricated priors. Ties prefer smaller retained capacity/temperature/lambda. Actual cache header unchanged CP size so no unequal unpriced persistent code. Root may skip cache calibration if no independent evidence/cost permits; explicit status.

## Efficient same-law evaluation

Source panel hidden ledger stores actual split FP32 h, int64 target and FP64 base target log p once per byte. For a block of m queries and actual K prior states, matrix dot against prior + current block keys; mask j<t before all sums. Even though teacher-forced vectorized evaluation physically has later raw bytes in the block, no future activation/label can contribute to earlier target. Unidirectional recurrent computations and actual target byte only in loss. For each theta, suffix logcumsumexp over ordered donor columns of masked scores (denominator) and same with nonmatching labels masked (numerator). Gather at max(0,t-K) for all candidate capacities. This shares dot matrix across theta and all K, avoids unstable subtractive prefix sums/underflow when shorter K excludes max score. Empty history falls back exact model law. Named cost O(m(K+m)d + number_theta*m(K+m) + number_offers*m), instead of recomputing dot and reductions separately for every capacity. Actual runtime unspecified. Candidate target columns retained in resource-admitted groups; if groups don't fit, repeat charged dot blocks; finite named workspace chooses block size from actual retained count and explicit planned tensor payload. If matrix path cannot fit, scalar log-space positive same-law fallback with no extra donor truncation. Torch intermediate/allocator/FP differences not strict byte memory or exact arithmetic. Actual AS and deadlines authoritative. Resource refusal is not proof candidate worse. No claimed GPU performance.

Deployment Reader.view(raw,a,s,b) resets only declared full-document/suffix view boundary, computes actual unidirectional hidden across all consecutive blocks, warms prefix with preserved state and actual prior pairs, no unnecessary warm cache score. Scored bytes use j<t mask, correct retained K, same positive mixture. Actual model call/input counters, retained-cache peak, matrix vs scalar work/stats. Fits RAWLM1 same full N and late full/suffix t>=2C, each suffix prefill C bytes and scores at most C; raw positions identical, not target length/gold hints. Full hidden state and actual cache beyond C retained in full arm; suffix reset deliberately removes old history. FP NLL and paired Gamma estimates distinguished from directed PST/DGR. Stronger memory-capable gradient comparator actual source only when completed. No claim equal memory capacity merely from same source, no exact GPU throughput/70B claim.

## Actual runner / integration

Stage `byte_recurrent_lm.py` as `byte_recurrent_lm.py`; latest `raw_lm_assay.py` supports kind `brm1`. Existing actual CPU Torch runtime according to root. Root supplies explicit measured/preregistered values, not examples as new defaults.

```sh
PYTHONPATH=<actual prior Torch runtime> python byte_recurrent_lm.py fit \
 --raw FIT.raw --metadata FIT_meta.json --out brm_source \
 --cp-cap <actual bytes> --as-limit <actual bytes> --seconds <actual full wall> \
 --seed <one fixed prior contract> --batch <source resource contract> \
 --threads <source resource contract> --unroll <prior context contract> \
 --max-epochs <budget/exposure contract> --eval-block <source runtime contract> \
 --workspace-bytes <actual named scratch/ledger cap> \
 [--cache-bytes <retained cache state budget> --calibration-bytes <complete-doc panel cap> --fit-seconds <declared full-fit allocation>]
```
If both optional cache budgets positive, explicit --fit-seconds required; total --seconds covers full source read/fit, split refit, calibration, serialization/decoder check, actual soft overrun reported. Actual AS before heavy imports. Full model `brm_source.bin`, source JSON report `brm_source.json`, atomic interim each completed epoch. No data reader for official unseen. Source SHA, complete document hashes, full/partial exposure, model size, selected actual cache header, actual wall/peak RSS, no online loss presented as frozen NLL.

RAWLM1 freeze arm example (actual paths/values only):
```json
{
  "name":"BRM", "role":"gradient", "kind":"brm1",
  "checkpoint":"brm_source.bin", "training_report":"brm_source.json",
  "checkpoint_sha_field":"cp_sha256",
  "runtime":{"threads": "<actual int>", "block":"<actual int>", "workspace_bytes":"<actual int>"}
}
```
Source binding defaults `source.sha256`; requires complete full-source epoch count and actual verified portable roundtrip. Freeze after source fit and before prospective intake, hashes actual recurrent source/local closure/runtime/CP. Recurrent memory-capable comparison flagged complete only with actual completed arm; equality of memory/fidelity still not claimed. The optional former BTM1 arm remains finite-window FP, not same memory comparator.

## Status

Core and RAWLM1 adapter syntax PASS. No source/TEST body read or model/control executed. Independent source/math critic PASS (source only, no executed control). Root sole authority for actual source, compute/wall/CP, selection and unseen retrieval.

