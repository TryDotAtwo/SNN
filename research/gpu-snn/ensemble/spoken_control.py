# SPDX-License-Identifier: Apache-2.0
"""Offline known-count acoustic control. Only return aggregate measurements."""
from time import perf_counter

import numpy as np
from scipy.stats import rankdata
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

if __package__:
    from .audio_tasks import _distance
else:
    from audio_tasks import _distance


def _cuts(bands, count, variance):
    """Min-cost partition. No annotations or absolute clock in this function."""
    n = len(bands)
    if n < count:
        raise ValueError("Too few acoustic frames for the count contract")
    # Undo log1p(power/eps). Common eps cancels under ranking. Each frame
    # is centered on its left hop boundary, including the first after a cut.
    energy = np.expm1(bands.astype(np.float64)).sum(axis=1)
    # Negative log evidence for a valley relative to a typical frame.
    # Empirical rank protects against recording gain and tied digital zeros.
    valley = np.zeros(n+1)
    valley[1:n] = np.log(rankdata(energy[1:], method="average") / n)
    best = np.full(n+1, np.inf)
    best[0] = 0.
    back = np.zeros((count, n+1), dtype=int)
    for j in range(count):
        end = np.arange(j+1, n-(count-j-1)+1)
        start = np.arange(j, end[-1])
        length = end[:, None] - start[None, :]
        # Gaussian duration penalty. Conditional on total length, centering
        # at n/count instead of a global mean adds a partition-independent term.
        cost = best[start][None, :] + (length-n/count)**2 / (2*variance)
        cost[length <= 0] = np.inf
        arg = cost.argmin(axis=1)
        back[j, end] = start[arg]
        best = np.full(n+1, np.inf)
        best[end] = cost[np.arange(len(end)), arg] + valley[end]
    cuts = [n]
    for j in reversed(range(count)):
        cuts.append(int(back[j, cuts[-1]]))
    return cuts[::-1]


def _describe(frames, valid, count, variance, bins):
    bands = frames[valid, :-1].astype(np.float64)  # omit elapsed-time channel
    cuts = _cuts(bands, count, variance)
    # Remove the recording's stationary log spectral offset. Keep spectral
    # changes, within-interval variation and duration. No other rows consulted.
    bands -= bands.mean(axis=0)
    out = []
    for lo, hi in zip(cuts, cuts[1:]):
        a = bands[lo:hi]
        # Exact means of piecewise-constant frames over equal relative bins,
        # also defined for unusually short positive segments.
        edge = np.linspace(0, len(a), bins+1)
        frame = np.arange(len(a))
        mass = np.maximum(0., np.minimum(edge[1:, None], frame+1)
                          - np.maximum(edge[:-1, None], frame))
        pooled = (mass @ a) * (bins / len(a))
        out.append(np.r_[pooled.ravel(), a.std(axis=0), np.log(len(a))])
    return np.asarray(out)


def evaluate(task, fit, seed):
    """Use the split already determined by seed in audio_tasks.load.

    The SVC is deterministic (no probability calibration). Timers start at
    prepared arrays and include partitioning, pooling and digit decisions.
    Full-window CPU inference, no capture, STFT, metric scoring or streaming.
    """
    x, mask = task["x"], task["mask"]
    split = int(task["ntrain"])
    if not 1 < fit < split < len(x):
        raise ValueError("Need separate training, validation and test data")
    with threadpool_limits(limits=1):
        start = perf_counter()
        labels = np.asarray(task["private"]["episodes"][:fit], dtype=int)
        count = labels.shape[1]  # fixed transcript length from training only
        lengths = mask[:fit].sum(axis=1)
        # Approximate exchangeable independent durations, including gaps.
        # Between-speaker speed variation may overestimate this variance.
        # One frame is the resolution floor. No hard duration truncation.
        variance = max(1., float(lengths.var(ddof=1)/count))
        # Balance temporal resolution and mean frames pooled per bin.
        bins = max(1, round(np.sqrt(lengths.mean()/count)))

        def features(i):
            return _describe(x[i], mask[i], count, variance, bins)

        train = np.concatenate([features(i) for i in range(fit)])
        model = make_pipeline(StandardScaler(), SVC(kernel="rbf"))
        model.fit(train, labels.ravel())
        training_s = perf_counter()-start

        def score(begin, end):
            t0 = perf_counter()
            predictions = [model.predict(features(i)).tolist() for i in range(begin, end)]
            elapsed = perf_counter()-t0
            # Only the scorer reads held-out transcripts, after decoding.
            refs = task["private"]["episodes"][begin:end]
            edits = [_distance(r, p) for r, p in zip(refs, predictions)]
            return dict(digit_error_rate=float(sum(edits)/sum(map(len, refs))),
                        exact_match=float(edits.count(0)/len(edits)),
                        inference_s=elapsed, latency_s=elapsed/(end-begin))

        return dict(training_s=training_s, val=score(fit, split), test=score(split, len(x)))
