# Audio tasks

Source: [Free Spoken Digit Dataset, Jakobovski and contributors, v1.0.10](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/v1.0.10), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Cite the dataset. The tagged archive is read in memory. Sequence construction, mixing and feature extraction are private transformations. Never export task objects, predictions, examples, speaker keys or paths. Publish only aggregate metrics and nonidentifying protocol metadata. The software license does not relicense audio.

Use Python, NumPy, SciPy and scikit-learn. Call `task = load(name, seed)`, `pred = compact(name, task)`, then `metrics(name, task, pred)`. Models receive x, valid lengths and only training targets. Predictions are float32 for the test suffix with the original padded time axis. Ignore padding. Keep task x unchanged for the compact path.

Shuffle the six speaker groups with the NumPy seed before constructing examples. Four train and two test groups reserve the minimum unseen pair for mixtures. The official recording split shares speakers. Tune within training speakers only. One split cannot establish population robustness.

## Timing

Mono 8 kHz signed PCM. The Hann window spans 256 samples (32 ms), with 50% overlap. Frame i uses samples strictly before (i+1) × 128, with zeros on the left and a final padded flush. Log powers use integer ERB-rate bands with float32 epsilon reference. Every model gets elapsed seconds. The compact comparator trains a two-hidden-layer MLP with each layer as wide as its input, using train-standardized current, difference, cumulative mean and initial features. Optimization uses scikit-learn defaults. Include preprocessing, accumulation, model, decoding or synthesis and flush in latency. Offline arrays alone do not measure streaming.

## speech

Each speaker contributes 100 shuffled five-digit strings, giving 400 train and 200 test strings. Five is a protocol choice dividing 500 recordings while permitting repeats and multiple transitions. Insert random silence from one hop to one window between digits. This synthetic speech has audible gaps and no coarticulation. No boundaries enter x. Frame supervision samples the window center, classes 0–9 plus blank 10. Collapse consecutive equal argmax labels before removing blanks, without a length constraint. Report total edit distance divided by total reference digits and fraction of exact strings.

## separation

Pair distinct speakers within each split, shuffle recordings and use each once, giving 1000 train and 500 test mixtures. Center and equalize clip RMS during offline stimulus generation. Randomize which source starts first. The second starts uniformly over positive sample offsets strictly inside the first clip. This excludes simultaneous starts, uses one test pair and can reward onset cues. Overlap is clip intersection divided by union, including residual silence.

Inputs come only from the sum. Predict earlier-source band power divided by summed individual powers (half in empty bands). Clip to [0,1], expand over bins and apply the estimate and complement to the complex mixture. Inverse STFT with overlap-add and crop to original length. Each output hop needs the following frame, adding one 16 ms hop relative to the hop end. Shared phase and finite bands limit reconstruction.

Report zero-centered scale-invariant SDR in dB with the better of two whole-record permutations, averaged over sources then records. Report mixture score and [SI-SDR improvement](https://arxiv.org/abs/2005.11262) over copying the mixture into both outputs. A float64 epsilon floor for projection and residual energies gives zero dB for a silent estimate. Interpret near-zero results with this caveat.
