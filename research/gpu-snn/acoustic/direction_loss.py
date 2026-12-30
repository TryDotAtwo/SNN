"""Offline digit and pair log losses with exact binary32 directional sums."""
import argparse
import csv
import math
from pathlib import Path

import numpy as np

from analysis import read, write


MODELS = ('joint', 'cut', 'acute', 'local', 'spatial', 'onebit')
LN2 = math.log(2.0)


def units(value):
    """Represent a finite binary32 logit as a Python integer times 2**-149."""
    numerator, denominator = float(value).as_integer_ratio()
    return numerator << (149 - (denominator.bit_length() - 1))


def upper_bits(rho):
    if rho == 0.0 or rho == 1.0:
        return rho
    # Equivalent to 1 - h2((1+rho)/2). Combine the two log terms
    # before summing to avoid cancellation of the terms linear in rho.
    return (rho * math.log1p(rho)
            + 0.5 * (1.0 - rho) * math.log1p(-rho * rho)) / LN2


def measure(scores, target, other):
    i = np.arange(len(target))
    a, b = scores[i, target], scores[i, other]
    signed = absolute = 0
    for x, y in zip(a, b):
        delta = units(x) - units(y)
        signed += delta
        absolute += abs(delta)

    z = scores.astype(np.float64)
    x, y = z[i, target], z[i, other]
    ce = np.logaddexp.reduce(z - x[:, None], axis=1)
    selection = np.logaddexp(0.0, y - x)
    # Relative to the larger in-pair logit, compare the other eight
    # classes with the combined mass of the two presented digits.
    z -= np.maximum(x, y)[:, None]
    z[i, target] = z[i, other] = -np.inf
    outside = np.logaddexp.reduce(z, axis=1)
    inside = np.logaddexp(0.0, -np.abs(x - y))
    content = np.logaddexp(0.0, outside - inside)
    return (len(i), float(ce.sum()), float(content.sum()), float(selection.sum()),
            signed, absolute)


def record(fold, key, totals):
    model, room, cross, noise = key
    n, ce, content, selection, signed, absolute = totals
    rho = max(0, signed) / absolute if absolute else 0.0
    selection_bits = selection / (n * LN2)
    return dict(fold=fold, model=model, room=room, cross=cross, noise=noise,
                n=n, ce_bits=ce / (n * LN2), content_bits=content / (n * LN2),
                selection_bits=selection_bits, gain_bits=1.0 - selection_bits,
                s_units=signed, abs_units=absolute, rho=rho,
                upper_bits=upper_bits(rho), safe_upper=rho ** 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('--out', type=Path, default=Path('direction'))
    args = parser.parse_args()
    records, pooled = [], {}
    for fold in range(3):
        d = args.data / str(fold)
        with (d / 'test.csv').open(newline='') as f:
            rows = list(csv.DictReader(f))
        target = np.array([int(r['target']) for r in rows])
        other = np.array([int(r['other']) for r in rows])
        conditions = {}
        for i, r in enumerate(rows):
            key = (r['room'], int(r['cross']), int(r['noise']))
            conditions.setdefault(key, []).append(i)
        for model in MODELS:
            scores, _, _ = read(d, model)
            for condition, ix in sorted(conditions.items()):
                key = (model,) + condition
                totals = measure(scores[ix], target[ix], other[ix])
                records.append(record(fold, key, totals))
                pooled.setdefault(key, []).append(totals)
    for key, folds in pooled.items():
        # Built-in sum preserves arbitrary precision for both integer sums.
        records.append(record('all', key, tuple(sum(v) for v in zip(*folds))))
    args.out.mkdir(exist_ok=True, parents=True)
    write(args.out / 'direction.csv', records)


if __name__ == '__main__':
    main()
