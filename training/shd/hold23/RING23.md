# HOLD23 — compact controls trained end to end

FP32 CPU Rust, one seed. No GPU speed or million-cell results here. Run reproduce.sh in a clean directory with events.rs, ring.rs and dense.rs. Training uses the same 5120 sequences, 1024 validation examples grouped by episode, 8 epochs of BPTT through all 100 ticks, Adam 0.001, batch 16. Select the earliest best validation checkpoint. Each standard split has 1024 queries from 128 independent backgrounds. Scores are exploratory.

Each spike cell has one learned incoming edge within a ring of 32, learned input and bias, gate offset and threshold. The continuous state tracks a signed target of magnitude three, with update fraction clamped from absolute drive minus offset. A triangular surrogate trains spike thresholds. The terminal linear classifier sees only the final spike mask. Tonic allows output at every step. Event suppresses output when every raw bin is below 3, but updates state. Frozen trains only the classifier. The GRU is fully dense with retention bias 3, reset after projection, and a linear classifier on the final state. All weights are FP32 little-endian, ordered by the offsets in the respective Rust files. SNN-128 has 18,944 parameters and GRU-32 has 16,736. Zero in the GRU spike column means inapplicable.

| Model | Long test % | No recurrent edges % | Cleared before query % | 12 distractor writes % |
|---|---:|---:|---:|---:|
| Event 64 | 98.83 | 98.73 | 26.27 | 96.94 |
| Event 128 | 100 | 99.90 | 25.78 | 99.87 |
| Tonic 128 | 99.71 | 99.71 | 25.00 | 99.54 |
| Frozen 128 | 61.33 | 60.06 | 25.88 | 29.10 |
| GRU 32 | 98.34 | 27.15 | 23.54 | 99.41 |

In the stress panel the same randomly selected address receives 0–12 additional writes per background. All three other addresses are queried in both orders on 256 new backgrounds. At width 128 the event spike fraction grows from 12.21% to 32.40% as interference grows, versus 39.77% to 39.53% for tonic. No-edges suppresses recurrent projections at inference while retaining each cell's own state. Clearing removes both types of memory. Evidence supports within-cell retention with little dependence on this ring. It does not show that recurrent projections never help.

### Length extrapolation

Fresh paired panel with base pauses of 60–65 steps and up to 1000 inserted steps before the query. Noise samples six channels with replacement per step. Replay-skip uses the original checkpoint and skips entire state transitions when all raw bins are below 3. Train-skip also uses the rule during training. It never sees tick labels. The generator's strong write and query amplitudes make event detection unusually easy.

| Model | Base % | +1000 noisy % | Replay-skip +1000 noisy % | Train-skip +1000 noisy % |
|---|---:|---:|---:|---:|
| Event 128 | 100 | 97.66 | 100 | 100 |
| GRU 32 | 98.05 | 30.47 | 99.61 | 99.22 |

Thus most of the apparent length advantage disappears with a matched event clock. The small residual score gap is not a demonstrated practical advantage. A direct decoder requires only four two-bit registers for this problem. Test larger address spaces and variable amplitudes before drawing capacity or real-stream conclusions. File suffix 23 denotes the 64-cell reference in ring23.csv and stress23.csv. The skip implementation is a quality control and uses different CPU data handling, unsuitable for timing comparisons.
