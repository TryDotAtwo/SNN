# SPDX-License-Identifier: Apache-2.0
"""CPU controls from prepared arrays to scores. No corpus loading or metric decoding.

One fit per task. Split monolithic sklearn adapters into fit/predict here so an
individual call and the remaining batch share the exact same trained model.
RSS is a Linux process high-water mark, including preexisting allocations.
"""
from time import perf_counter
import sys

import numpy as np
from threadpoolctl import threadpool_limits

if __package__:
    from . import address, detection, physical, sources
else:
    import address, detection, physical, sources


def _rss():
    if not sys.platform.startswith("linux"):
        return None
    import resource
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


def _audio(x):
    prev = np.pad(x[:, :-1], ((0, 0), (1, 0), (0, 0)))
    mean = x.cumsum(1) / np.arange(1, x.shape[1]+1, dtype=np.float32)[None, :, None]
    return np.concatenate((x, x-prev, mean, np.broadcast_to(x[:, :1], x.shape)), axis=-1)


def _fit(name, train, seed):
    x, y, valid = (train[k] for k in ("x", "y", "mask"))
    k = y.shape[-1]

    def empty(a):
        return np.zeros((*a.shape[:2], k), np.float32)

    if name in ("memory", "anomaly"):
        method = address.compact if name == "memory" else detection.compact
        def known(a, mask):
            return method(name, dict(ntrain=0, private=train["private"], x=a, y=empty(a)))
        return known, None

    if name in ("forecast", "control"):
        model = physical._model(name, train)
        def predict(a, mask):
            return model(a.reshape(-1, a.shape[-1])).reshape(*a.shape[:2], k).astype(np.float32)
        return predict, model

    if name == "symbol":
        model = sources._Context(train)
        def symbols(a, mask):
            out = empty(a)
            for i, row in enumerate(a.argmax(-1).tolist()):
                for t in range(len(row)):
                    out[i, t] = np.log(model.predict(row[:t+1]))
            return out
        return symbols, model

    if name in ("image", "series", "events"):
        from sklearn.model_selection import GridSearchCV
        from sklearn.preprocessing import normalize
        from sklearn.svm import SVC
        def features(a):
            if name == "events":
                return normalize(np.sqrt(a.sum(axis=1)))
            return a.reshape(len(a), -1)
        model = SVC(kernel="rbf", gamma="scale")
        if name != "events":
            model = GridSearchCV(model, {"C": [1., np.sqrt(len(x)), float(len(x))],
                                         "gamma": ["scale", "auto"]}, n_jobs=1)
        model.fit(features(x), y[:, -1].argmax(-1))
        def terminal(a, mask):
            out = empty(a)
            out[:, -1] = model.decision_function(features(a))
            return out
        return terminal, None

    if name not in ("speech", "separation"):
        raise ValueError(name)
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    from sklearn.preprocessing import StandardScaler
    a, b = _audio(x)[valid], y[valid]
    scaler = StandardScaler().fit(a)
    cls = name == "speech"
    model = (MLPClassifier if cls else MLPRegressor)(
        hidden_layer_sizes=(a.shape[1], a.shape[1]), random_state=int(seed) % 2**32)
    model.fit(scaler.transform(a), b.argmax(1) if cls else b)
    def audio(test, mask):
        z = scaler.transform(_audio(test)[mask])
        out = empty(test)
        if cls:
            prob = np.zeros((len(z), k), np.float32)
            prob[:, model.classes_] = model.predict_proba(z)
            out[mask] = np.log(np.maximum(prob, np.finfo(np.float32).tiny))
        else:
            out[mask] = model.predict(z)
        return out
    return audio, None


def _closed(name, train, model, initial, out):
    state = initial
    for t in range(out.shape[1]):
        out[:, t] = model(state)
        state = physical.advance(name, train, state, out[:, t])


def run(name, task, fit, seed):
    """Return float32 scores, optional closed-loop outputs and aggregate stats.

    Durations are wall seconds. First record is consumed exactly once. The
    remaining batch period is amortized, not a streaming latency percentile.
    Generation counts T continuations, excluding the supplied prompt.
    """
    if not 0 < fit < task["ntrain"] < len(task["x"]):
        raise ValueError("Expected nonempty fit, validation and test splits")
    start = perf_counter()
    rss0 = _rss()
    # Import numerical libraries before applying native thread limits.
    import sklearn.preprocessing
    import sklearn.neural_network
    import sklearn.svm
    import sklearn.model_selection
    with threadpool_limits(limits=1):
        train = {key: task[key][:fit] for key in ("x", "y", "mask")}
        keys = {"control": ("A", "B", "P", "gain", "limit"),
                "memory": ("query_tick",)}.get(name, ())
        train.update(ntrain=int(fit), private={key: task["private"][key] for key in keys})
        a, mask = task["x"][fit:], task["mask"][fit:]
        t0 = perf_counter()
        predict, model = _fit(name, train, seed)
        t1 = perf_counter()
        first = predict(a[:1], mask[:1])
        t2 = perf_counter()
        rest = predict(a[1:], mask[1:])
        t3 = perf_counter()
        scores = np.concatenate((first, rest), axis=0)
        del first, rest
        t4 = perf_counter()
        stats = dict(setup_s=t0-start, fit_s=t1-t0, first_input_s=t2-t1,
                     batch_s=t3-t2, batch_period_s=(t3-t2)/(len(a)-1),
                     infer_s=t4-t1, setup_fit_infer_s=t4-start,
                     input_array_bytes=int(task["x"].nbytes),
                     score_bytes=int(scores.nbytes), process_peak_before_bytes=rss0,
                     process_peak_after_scores_bytes=_rss(), native_thread_limit=1)
        rollout = None
        if name in ("forecast", "control"):
            r0 = perf_counter()
            rollout = np.empty_like(scores)
            _closed(name, train, model, a[:1, 0], rollout[:1])
            r1 = perf_counter()
            _closed(name, train, model, a[1:, 0], rollout[1:])
            r2 = perf_counter()
            stats.update(rollout_s=r2-r0, rollout_first_input_s=r1-r0,
                         rollout_batch_period_s=(r2-r1)/(len(a)-1),
                         rollout_bytes=int(rollout.nbytes))
        if name == "symbol":
            g0 = perf_counter()
            history = [int(a[0, 0].argmax())]
            for _ in range(a.shape[1]):
                history.append(int(model.predict(history).argmax()))
            generated = history[1:]
            stats.update(generation_s=perf_counter()-g0, generated_length=len(generated),
                         generated_distinct=len(set(generated)))
            # Only score the completed free run against the first validation target.
            stats["generated_matches"] = int(np.count_nonzero(
                task["y"][fit].argmax(-1) == np.asarray(generated)))
        stats["process_peak_after_bytes"] = _rss()
    return scores, rollout, stats
