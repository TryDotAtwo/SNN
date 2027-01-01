# Frozen prospective WikiText-2 raw-v1 TEST

Before accessing the official test member, six already trained and
independently scored model checkpoints, full-document geometry, source
admission rules and executable protocol were frozen. No fitting, selection,
or checkpoint changes occurred after acquisition. This is one frozen
evaluation, not a source for further training or architecture choices.

Pinned official dataset: Salesforce/wikitext, revision
b08601e04326c79dfdd32d625aee71d232d685c3,
wikitext-2-raw-v1/test-00000-of-00001.parquet.
The admitted stream had 1,287,656 bytes in 62 heading-defined documents.
Zero exact whole-document duplicates with TRAIN or the entire previously
fetched official validation split, and zero repeated TEST documents.
Near-duplicate exclusion is not claimed.

| Model | Raw bits/byte (lower better) | Full-code bits/byte |
|---|---:|---:|
| FNG | 2.10041884 | 3.53548535 |
| DGR | 2.09751000 | 3.53273804 |
| BOP | 2.09660091 | 3.53386677 |
| Local-only global | 2.08830051 | 3.56525399 |
| Local-only matched | 2.09077918 | 3.55106981 |
| ROP causal memory | **2.06736438** | 3.59180879 |

Against BOP, new causal memory has raw gain
[37646.603376935, 37646.603400015] bits, 1.39% lower raw log loss.
It exceeds the measured frozen global local control by 26,958.54 raw bits,
and the matched one by 30,150.21 raw bits. The additional ROP checkpoint
cost is 112,256 bits relative to BOP; on this short test its paid gain
is negative [-74609.396623065, -74609.396599985] bits. DGR is the best
full-code paid arm on this test. The already-trained model's predictive
quality and one-off standalone compression are separate quantities.

One DGR original target+mask pass and one FNG leaf pass, then proper
decoded common-law corrections on those same target positions. Full
wall 35.624 s; peak RSS 297612 KiB. Exact directionally bounded scores,
no re-run. No reasoning benchmark, latent-state superiority, GPU
throughput or universal local-family claim.

Only evaluator source and aggregate results are published; raw text,
private document identifiers, full freeze manifest, learned numerical
values and model binaries are not included. Future training excludes
this test from selection and tuning.
