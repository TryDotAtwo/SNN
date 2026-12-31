Frozen before source download, 2026-12-31 05:40 UTC. Mechanism: train only on old PG2600 1 MiB FIT; learned causal context-gated native UTF8 chunks TAP2 vs identical UAP1 base. Test entire publicly available Project Gutenberg PG1342 Pride and Prejudice (different author, same English fiction, not viewed). Official UTF8 source https://www.gutenberg.org/cache/epub/1342/pg1342.txt; remove outer header/footer by START marker LF to END marker, keep raw body exactly, no fitting, no sample choice, require UTF8. One run. Raw gain interval and paid gain subtract exact 155-byte outer wire, no claims about language reasoning. Alternative no further new data: cost about baseline event compilation 1 min plus exact score <1s, justified because sign changes decision on token architecture. Negative transfer closes current TAP2 no refit. Frozen hashes:
61a7aba4d85d9983b56cd8f641bb0310c122252565ab3632cb2a0da80ff56ea7  tap_train.Q2rGBZet/context.model.bin
8b566870d8e0b8e8921ec64bf65786d58eb43a3e25dfabdcf1f3405e2532e03b  tap_train.Q2rGBZet/score.cpp
e539a7a5d5d74828d3943bea9bc0029366d0a9c61c1ec4b3f24253c9f4051ee9  tap_train.Q2rGBZet/fit.cpp
8aaa5a6136621fb32c72c2c236fa40445c1d2244e641dbbeae35c1501220c5b3  tap_train.Q2rGBZet/score
bdfb3a092f464f7e8a16e2b7570924ad07047ff01a53616202b11d013b1a0d1a  warpeace_scale_utf8_q8.bin
e4389cc4c91035f7811cfed3b2de56d2ca3d62b6df7588d5e9c929ddffff54fc  warpeace_scale_apx.abi
b3923e73cda3ba9402d59bb666655df1223161bc305b803b6ff283e674c4588d  apq_valid_events
2b53e38f1354bd19db40607de8ba2141b7f79bc7d73c3d5831e99fa86b55928b  apq_valid_events.cpp
-rw-r--r-- 1 agent agent 2772630 Dec 31 06:34 warpeace_scale_apx.abi
