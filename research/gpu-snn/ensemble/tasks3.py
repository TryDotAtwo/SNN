# SPDX-License-Identifier: Apache-2.0
"""Single-warp task interface, following phase two at 327b48c81a206fd55495557debc88966e95fb646."""
import numpy as np
from scipy.special import logsumexp

import choice
import compact_panel
import evaluate


def _cut(task):
    n = task["ntrain"]
    if "episodes" in task["private"]:
        # Keep the final training speaker or mixture pair together.
        per_group = 2 if task["family"] == "regression" else 1
        groups = task["meta"]["train_speakers"] // per_group
        return int((groups - 1) * (n // groups))
    return int(task["fit_count"] if "fit_count" in task else choice.split(n))


def load(name, seed):
    task = evaluate.adapters[name].load(name, seed)
    return task, _cut(task)


def evaluate_split(name, task, start, stop, scores, rollout=None, beta=None):
    """Score one contiguous split. Pass validation beta unchanged to symbol test."""
    n = task["ntrain"]
    if not 0 <= start < stop <= len(task["x"]) or start < n < stop:
        raise ValueError("expected a nonempty split without crossing the test boundary")
    part = evaluate.subset(task, start, stop)
    end = task["family"] == "end_class"
    scores = np.asarray(scores)
    shape = part["y"].shape
    if scores.shape != shape and not (end and scores.shape == (shape[0], 1, shape[2])):
        raise ValueError("score dimensions differ from the selected targets")
    if not np.isfinite(scores).all():
        raise RuntimeError("nonfinite predictions")
    if end:
        y, z = part["y"][:, -1], scores[:, -1]
    else:
        y, z = part["y"][part["mask"]], scores[part["mask"]]
    if task["family"] == "regression":
        loss = float(np.mean((y - z) ** 2, dtype=np.float64))
        metrics = dict(teacher_mse=loss)
    else:
        truth = y.argmax(1)
        correct = int((truth == z.argmax(1)).sum())
        loss = 1. - correct / len(y)
        metrics = dict(accuracy=1. - loss, correct=correct, decisions=len(y))

    if name == "symbol":
        if beta is None:
            if (start, stop) != (_cut(task), n):
                raise ValueError("fit inverse temperature on the entire validation split only")
            beta = evaluate.temperature(y, z)
        beta = float(beta)
        if not np.isfinite(beta) or beta < 0:
            raise ValueError("invalid inverse temperature")
        logits = beta * z.astype(np.float64)
        loss = float(np.mean(logsumexp(logits, axis=1)
                             - logits[np.arange(len(y)), truth]) / np.log(2))
        metrics.update(bits_per_symbol=loss, inv_temperature=beta)
    elif name in ("speech", "separation", "anomaly"):
        metrics.update(evaluate.adapters[name].metrics(name, part, scores))
        if name == "speech":
            loss = metrics["digit_error_rate"]
        elif name == "separation":
            loss = -metrics["si_sdri_db"]
        else:
            hits = metrics["detected"]
            denom = 2 * hits + metrics["missed"] + metrics["false_alarms"]
            loss = 1. - 2 * hits / denom if denom else 0.
            metrics["event_f1"] = 1. - loss
    elif name in ("forecast", "control"):
        if rollout is None or np.shape(rollout) != shape:
            raise ValueError("expected a closed trajectory matching the selected targets")
        u = np.asarray(rollout)
        if not np.isfinite(u).all():
            raise RuntimeError("nonfinite closed trajectory")
        metrics.update(evaluate.physical.metrics(name, part, u))
        if name == "control":
            loss = metrics["cost"]
        else:
            loss = metrics["state_rmse"]
            steps = np.unique(np.r_[1, 2**np.arange(int(np.log2(u.shape[1])) + 1), u.shape[1]])
            metrics["raw_horizon_rmse"] = {
                str(i): float(np.sqrt(((u[:, i-1].astype(float) -
                                        part["y"][:, i-1])**2).sum(1).mean()))
                for i in steps
            }
    return metrics, float(loss), beta


def compact(name, task, fit, seed):
    """Same CPU baseline, timing scope, and validation/test metrics as phase two."""
    if fit != _cut(task):
        raise ValueError("compact control must use the phase-two fit boundary")
    scores, trajectory, stats = compact_panel.run(name, task, fit, seed)
    result = evaluate.evaluate(name, task, fit, scores, trajectory)
    result["cost"] = stats
    return result
