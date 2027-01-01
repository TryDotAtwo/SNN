# Phase 130 — frozen prospective WikiText-2 validation

The root froze four physically decoded checkpoints, runtime/decoder/source-geometry identities and the evaluation protocol before acquiring the official pinned validation member (Salesforce/wikitext, revision b08601e04326c79dfdd32d625aee71d232d685c3, raw-v1). The exact train source was 10,914,845 UTF-8 stored-text bytes / 629 heading-defined docs. The fresh validation member was 657,209 parquet bytes, serialized to 1,144,248 target bytes / 60 nonempty heading-defined docs; no exact whole-doc train duplicates or later panel repetitions. No near-duplicate guarantee, no test split, no tuning, no new learned-state SQA checkpoint (Phase 129 resource partial). Exact provenance and aggregate receipts only.

| Model | Physical CP (bytes) | Full NLL (bit/byte) | Full NLL + CP fee (bit/byte) |
|---|---:|---:|---:|
| BRM1 two-layer tied byte LSTM | 226873 | 2.85693602 | 4.44311664 |
| Embedded FNG | 230984 | 2.06746169 | 3.68238433 |
| Embedded DGR | 231010 | 2.06584918 | 3.68095360 |
| ICP1 static odds layer | 231030 | 2.06579966 | 3.68104391 |

Actual directed intervals for FNG/DGR/ICP, FP numerical for BRM (not certified rounding). ICP's NLL is 27.69% below this conventional LSTM, BUT almost all the difference is already furnished by FNG. DGR adds [1845.114877229731,1845.1148773744644] raw bits vs FNG and pays its additional 208 physical code bits, gain [1637.114877229731,1637.1148773744644]. ICP improves raw NLL vs DGR by about 56.6623 bits but incurs 160 extra code bits and loses about 103.3377 paid bits; best paid is DGR. This is a direct instance of failure to transfer a source-paid additional static edit as a paid improvement. The useful additional learned copy/provider effect is small; the experiment does not prove a qualitatively superior new architecture or ordinary neural underperformance in general.

The paired late target geometry: exactly 1,082,808 identical late targets after 2C; C=512 warm bytes per 512-target block (2144 blocks, warm 1,097,728 bytes; full+suffix observations 3,324,784). Full reader retains causal article history, suffix reader resets origin and warms the same fixed preceding C bytes. DGR's additional full-history gain relative to FNG is [647.8787091542326,647.8787094499567] bits; FNG's full-suffix difference encloses zero, BRM numeric difference -0.000599 bits (not certified). This is modest evidence of old-prefix usefulness for this copy/provider mechanism, not evidence of reasoning, free-generation quality, a generic learned state, or 70B/GPU equivalence.

Actual total grouped evaluation wall 128.9552293 s: DGR/ICP shared old traversal 62.5031596 s, FNG separate 12.6829739 s, BRM 53.0239016 s. These are full/paired scoring groups and share setup, not matched online inference benchmark. Source construction stage receipts: FNG fit 58.16393 s, calibration 44.28211 s, source score 1.22590 s; DGR fit 213.03576 s; ICP stage 250.38792 s; BRM fit 1200.21332 s plus independent source score 244.06541 s. This is a stage ledger, not the total research search cost (other unsuccessful branches, preparation and reuse must be charged for a standalone full-cost comparison). $0 rented GPU expense.

Independent critic PASS actual frozen/complete aggregate; no raw or test exposure prior to freeze. Actual source controller and dependencies included; local freeze and per-doc outputs intentionally not published (private local paths and records). The aggregate retains exact integer likelihood intervals and complete geometry.
