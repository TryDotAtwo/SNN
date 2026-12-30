"""Synthetic, dimensionless rotating linear system. See detection.md."""
import numpy as np


# Experiment contract in units of one amplitude decay time.
_RATE = 10
_NORMAL = 8 * _RATE
_FAULT = 2 * _RATE
_T = 100 * (_NORMAL + _FAULT)
_N = 2 * (100_000 // (2 * _T))
_ANGLE = 2 * np.pi / _RATE
_A = np.exp(-1 / _RATE) * np.array([
    [np.cos(_ANGLE), -np.sin(_ANGLE)],
    [np.sin(_ANGLE), np.cos(_ANGLE)],
])
_SIGMA = np.sqrt(-np.expm1(-2 / _RATE))
# One innovation standard deviation along one of four signed actuator axes.
_MU = np.array([[0., 0.], [1., 0.], [-1., 0.], [0., 1.], [0., -1.]])


def load(name="anomaly", seed=0):
    if name != "anomaly":
        raise ValueError(name)
    x = np.empty((_N, _T, 2), np.float32)
    y = np.zeros((_N, _T, 2), np.float32)
    for i, sub in enumerate(np.random.SeedSequence(seed).spawn(_N)):
        rng = np.random.default_rng(sub)
        state = np.zeros(_T, dtype=np.intp)
        start = rng.geometric(1 / _NORMAL)
        while start < _T:
            end = start + rng.geometric(1 / _FAULT)
            state[start:end] = rng.integers(1, len(_MU))
            start = end + rng.geometric(1 / _NORMAL)
        y[i, :, 1] = state != 0
        y[i, :, 0] = state == 0
        noise = rng.standard_normal((_T, 2))
        z = noise[0]  # stationary normal state
        x[i, 0] = z
        drive = _SIGMA * (noise + _MU[state])
        for t in range(1, _T):
            z = _A @ z + drive[t]
            x[i, t] = z
    return dict(x=x, y=y, mask=np.ones((_N, _T), bool), ntrain=_N // 2,
                family="step_class", private={},
                meta=dict(dataset="synthetic_rotating_load_v1", seed=int(seed),
                          ticks=_N * _T, samples_per_decay=_RATE,
                          normal_mean_ticks=_NORMAL, fault_mean_ticks=_FAULT))


def compact(name, task):
    """Model-informed online state posterior, using no future observations."""
    if name != "anomaly":
        raise ValueError(name)
    x = task["x"][task["ntrain"]:].astype(np.float64)
    batch, ticks, _ = x.shape
    scores = np.zeros((batch, ticks, 2), np.float32)
    scores[:, 0, 0] = 1
    transition = np.eye(len(_MU)) * (1 - 1 / _FAULT)
    transition[1:, 0] = 1 / _FAULT
    transition[0, 0] = 1 - 1 / _NORMAL
    transition[0, 1:] = 1 / (_NORMAL * (len(_MU) - 1))
    p = np.zeros((batch, len(_MU)))
    p[:, 0] = 1
    penalty = .5 * (_MU * _MU).sum(axis=1)
    for t in range(1, ticks):
        residual = (x[:, t] - x[:, t - 1] @ _A.T) / _SIGMA
        p = (p @ transition) * np.exp(residual @ _MU.T - penalty)
        p /= p.sum(axis=1, keepdims=True)
        scores[:, t, 0] = p[:, 0]
        scores[:, t, 1] = p[:, 1:].sum(axis=1)
    return scores


def metrics(name, task, pred):
    """New alarms only. Terminal censored events reported separately."""
    if name != "anomaly":
        raise ValueError(name)
    test = task["y"][task["ntrain"]:]
    scores = np.asarray(pred)
    if scores.shape != test.shape or not np.isfinite(scores).all():
        raise ValueError("Expected finite scores with shape [Ntest,T,2]")
    fault = test[..., 1].astype(bool)
    alarm = scores.argmax(axis=-1).astype(bool)
    rising = alarm & ~np.pad(alarm[:, :-1], ((0, 0), (1, 0)))
    normal_ticks = int((~fault).sum())
    false = int((rising & ~fault).sum())
    delays, waits = [], []
    censored = censored_hits = 0
    for active, edges in zip(fault, rising):
        changes = np.diff(np.r_[0, active.astype(np.int8), 0])
        for a, b in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
            hits = np.flatnonzero(edges[a:b])
            if b == len(active):
                censored += 1
                censored_hits += int(hits.size > 0)
                continue
            if hits.size:
                delays.append(int(hits[0]))
            waits.append(int(hits[0]) if hits.size else int(b - a))
    events, detected = len(waits), len(delays)
    return dict(normal_ticks=normal_ticks, false_alarms=false,
                false_alarms_per_1000_normal_ticks=1000 * false / normal_ticks,
                normal_alarm_fraction=int((alarm & ~fault).sum()) / normal_ticks,
                events=events, detected=detected, missed=events - detected,
                miss_fraction=(events - detected) / events if events else None,
                mean_delay_ticks=float(np.mean(delays)) if detected else None,
                mean_wait_capped_ticks=float(np.mean(waits)) if events else None,
                censored_events=censored, censored_detected=censored_hits,
                tick_accuracy=float(np.mean(alarm == fault)))
