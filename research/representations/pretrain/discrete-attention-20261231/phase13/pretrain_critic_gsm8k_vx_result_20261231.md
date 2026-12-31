# Secondary frozen GSM8K memory-provenance evaluation
Independent critic, 00:47 UTC. This is a separately authorized one-time comparison of training agent's already-frozen VX1 heads **on the binary joint GRA1 base**, not composed GRC1 and not jointly trained with the main four-arm experiment. Parent approved both CP hashes and raw-only metric before this secondary run. Same official TEST file SHA 3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14, 1,319 docs / 704,499 raw bytes. No refit, no question-only accuracy claim, no test cases/labels passed to fit agent.
- Frozen parent GBG1+GRA1: 872,220 bytes, base SHA c4ba8535702c331ab7dbe202fe61b33a09fd5db6df72a1def867461e6d55573c, grammar SHA 3d394007e7eb936612f29f12d1a24373f6523c152aba11d97b905ee4ec322b4f.
- Adaptive lexical-only VX1: 497 B, SHA 5abce4000b99bf9a3b839b1ed0c2c9f780bdcd262aa9ad0062a5b6ebba58aaf9.
- Additional causal producer-age vocabulary VX1: 521 B, SHA 3cc2d9aed70f5527b7c910cd0bc477804adf0eb2fbaf513d067c80ef2090ff2a.
- Producer event allowed only after matching entire native arithmetic output atom and its suffix observed, excludes copy/min/max/literal and non-digit rendering. Raw source snapshots prior to digit-run first byte; matched lexical uses same learned context/gate DP and raw past digit ages. Exact whole-run likelihood relative to proper root law, final censored run no fictitious hazard. Scope learned source address, not semantic answer generation.
- Frozen TRAIN fit +214.283738 nats raw and +81.199479 nats after extra 24 B, all selected producer age0; no final numeric-run difference, lexical matches globally decreased. 
## Independent TEST result
All raw bits/byte: lexical 1.8593366564057743, producer 1.8593631937814803. Relative producer **worse by 12.958770992969221 nats** before cost, worse by 146.0430296605 nats after additional 192 bits (24 B). Total parent+head bytes 872717 vs872741. 376 docs improved,237 worsened,706 tied, but aggregate unfavorable. 3,406 accepted causal arithmetic producer events; 37,944 digit-run opportunities (36,625 complete; 1,319 final censored).
| Preregistered scope | N | lexical/producer gains nats over binary GRA1 | lexical/producer matching offers |
|---|---:|---:|---:|
| All | 37,944 | 23171.368790 / 23158.410019 | 15082 / 15005 |
| Complete | 36,625 | 17977.877573 / 17964.918802 | 13865 / 13788 |
| Prior produced value not latest raw | 4,580 | 6300.346918 / 6406.144362 | 2585 / 2597 |
| Actual producer address offered | 265 | 296.501712 / 386.019579 | 90 / 92 |
| Producer offer not latest raw | 97 | 80.007701 / 171.336212 | 34 / 40 |
| Final censored numeral | 1,319 | 5193.491217 / 5193.491217 | 1217 / 1217 |

All overall 13 new matching offers and 90 lost; selective prior-produced cohort +105.79744 nats and +12 offers, not enough for whole law. Matching source offers are not generated semantic answers. This answers descriptive provenance question only. No future test tuning. Reject extra producer-address vocabulary on matched heldout NLL/full code evidence; lexical memory alone remains useful raw modeling.
Run 5.3912 s, peak 90,008 KiB on CPU evaluator using exact causal logratio, not full all-byte actual deployment throughput. Source/artifacts:
- pretrain_critic_gsm8k_vx_result_20261231.json
- pretrain_critic_gsm8k_vx_eval_20261231.py (verified pinned source/CP loader wrapper)
- training source pretrain_value_arithmetic_bridge.py SHA64ddbbc29a268e6ba44a03ebd383e4d6e17fd8e233d055c76c3f9e90a95f8a3c; pretrain_value_eval.py SHA295167bf31a39ab04763e2983c53a99233324dc30ce1d0f38b9f438d94305fa5; pretrain_value_run_law.py SHAdc32015d5c56479005a1fa9a213d947a90e6040753a2fc9b15da42ce489ea725; pretrain_value_selector.py SHA0b1d6166bf1bb27828b87ca0526c9bc85549f0cfca26a3fd6614fc46d84acc15.
