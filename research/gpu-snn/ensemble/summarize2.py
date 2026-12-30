# SPDX-License-Identifier: Apache-2.0
"""Summarize each phase-two report independently. CLI emits a JSON array.

A contrast uses treatment minus control loss and treatment / control latency.
Wins refer to lower treatment loss. Missing observations are omitted separately
for each statistic. Widths are matched within a report, never across tasks.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import median
import sys
from urllib.parse import unquote, urlsplit
from urllib.request import urlopen


PAIRS = (
    ("local", "baseline"), ("evolution", "local"), ("upper", "baseline"),
    ("hierarchy", "upper"), ("learned", "sparse"), ("sparse", "baseline"),
    ("dense", "sparse"), ("full", "full_open"), ("full", "wrong_address"),
    ("full_sparse", "full"), ("full_open", "hierarchy"), ("full", "baseline"),
)


def _finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def _latency(row):
    x = row.get("latency_s")
    return x if _finite(x) and x >= 0 else None


def _rank(row):
    latency = _latency(row)
    return (row["val_loss"], math.inf if latency is None else latency, row["id"])


def _choice(rows):
    best = min(rows, key=_rank, default=None)
    if best is None:
        return None
    test = best.get("test_loss")
    return dict(id=best["id"], variant=best["variant"], width=best["width"],
                val_loss=best["val_loss"], latency_s=_latency(best),
                test_loss=test if _finite(test) else None)


def _contrast(treatment, control):
    widths = sorted(treatment.keys() & control.keys())
    diffs, ratios = [], []
    for width in widths:
        a, b = treatment[width], control[width]
        x, y = a.get("test_loss"), b.get("test_loss")
        if _finite(x) and _finite(y) and math.isfinite(x - y):
            diffs.append(x - y)
        t, c = _latency(a), _latency(b)
        if t is not None and c and math.isfinite(t / c):
            ratios.append(t / c)
    return dict(widths=widths, wins=sum(d < 0 for d in diffs),
                losses=sum(d > 0 for d in diffs), ties=diffs.count(0),
                median_loss_delta=median(diffs) if diffs else None,
                latency_pairs=len(ratios),
                median_latency_ratio=median(ratios) if ratios else None)


def summarize(report):
    """Keep diagnostic controls in contrasts but exclude them from deployment."""
    groups, deploy = {}, []
    for row in report.get("rows") or ():
        if not _finite(row.get("val_loss")):
            continue
        if row.get("deploy", True):
            deploy.append(row)
        group = groups.setdefault(row["variant"], {})
        width = row["width"]
        if width not in group or _rank(row) < _rank(group[width]):
            group[width] = row
    out = {key: report.get(key) for key in ("task", "status", "revision")}
    out["best_deployable"] = _choice(deploy)
    out["variants"] = {key: _choice(rows.values()) for key, rows in sorted(groups.items())}
    out["contrasts"] = {
        a + "_vs_" + b: _contrast(groups[a], groups[b])
        for a, b in PAIRS if a in groups and b in groups and groups[a].keys() & groups[b].keys()
    }
    return out


def _read(source):
    if "://" not in source:
        with Path(source).open(encoding="utf-8-sig") as stream:
            return json.load(stream)
    url = urlsplit(source)
    parts = unquote(url.path).split("/")
    if (url.scheme != "https" or url.netloc != "huggingface.co"
            or parts[:5] != ["", "datasets", "TryDotAtwo", "snn-gpu-results", "resolve"]
            or len(parts) < 10 or parts[6:9] != ["research", "gpu-snn", "ensemble"]
            or any(p in ("", ".", "..") or chr(92) in p for p in parts[5:])
            or not parts[-1].endswith(".json")):
        raise ValueError("expected a local path or an ensemble result URL on Hugging Face")
    with urlopen(source) as stream:
        return json.load(stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", help="local JSON file or HF dataset resolve URL")
    args = parser.parse_args()
    summaries = [summarize(_read(source)) for source in args.sources]
    json.dump(summaries, sys.stdout, separators=(",", ":"), allow_nan=False)
    print()


if __name__ == "__main__":
    main()
