# SPDX-License-Identifier: Apache-2.0
"""Three public task adapters. See sources.md for split and context contracts."""
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

if __package__:
    from .signals import acquire, records
else:
    from signals import acquire, records


ALICE = "https://www.gutenberg.org/cache/epub/11/pg11.txt"


def _task(x, y, mask, n, family, private, meta):
    meta.update(N=len(x), T=x.shape[1], D=x.shape[2], K=y.shape[2], ntrain=int(n))
    return dict(x=np.ascontiguousarray(x, dtype=np.float32), y=y, mask=mask,
                ntrain=int(n), family=family, private=private, meta=meta)


def _symbols():
    raw, sha = acquire(ALICE, Path("inputs") / "pg11.txt")
    text = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    start, end = (re.search(r"(?im)^\*\*\* " + marker +
                            r" OF THE PROJECT GUTENBERG EBOOK .+?\*\*\*[ \t]*$", text)
                  for marker in ("START", "END"))
    if not start or not end or end.start() <= start.end():
        raise ValueError("missing Gutenberg boundaries")
    book = text[start.end():end.start()]
    # A standalone chapter heading excludes the title and contents list.
    book = book[re.search(r"(?m)^CHAPTER I\.[ \t]*$", book).start():].strip()
    cut = len(book) * 4 // 5
    train, test = book[:cut], book[cut:]
    width = int(np.median([len(s) for s in train.splitlines() if s.strip()]))
    vocab = ("<UNK>", *sorted(set(train)))
    index = {s: i for i, s in enumerate(vocab)}

    def pairs(part):
        ids = np.fromiter((index.get(c, 0) for c in part), dtype=np.int32)
        stop = ((len(ids) - 1) // width) * width
        return ids[:stop].reshape(-1, width), ids[1:stop+1].reshape(-1, width)

    a, b = pairs(train)
    c, d = pairs(test)
    eye = np.eye(len(vocab), dtype=np.float32)
    x, y = eye[np.vstack((a, c))], eye[np.vstack((b, d))]
    return _task(x, y, np.ones(x.shape[:2], bool), len(a), "step_class",
                 dict(vocab=vocab), dict(url=ALICE, sha256=sha, split_at=cut,
                                         characters=len(book)))


def load(name, seed):
    if name == "symbol":
        return _symbols()
    if name == "image":
        import sklearn
        from sklearn.datasets import load_digits
        from sklearn.model_selection import train_test_split
        data = load_digits()
        train, test = train_test_split(np.arange(len(data.target)), test_size=0.2,
                                       stratify=data.target, random_state=int(seed))
        order = np.r_[train, test]
        x = data.images[order].astype(np.float32) / 16
        labels, n = data.target[order], len(train)
        meta = dict(dataset="sklearn.datasets.load_digits", version=sklearn.__version__)
    elif name == "series":
        values, labels, n, src = records("control", seed)
        x = values[:, :, None]
        meta = dict(url=src["url"], sha256=src["sha256"])
    else:
        raise ValueError(name)
    meta.update(seed=int(seed))
    k = len(np.unique(labels[:n]))
    mask = np.zeros(x.shape[:2], bool)
    mask[:, -1] = True
    y = np.zeros((*mask.shape, k), np.float32)
    y[np.arange(len(x)), -1, labels] = 1
    return _task(x, y, mask, n, "end_class", {}, meta)


class _Context:
    """Count recurrent suffixes and interpolate via Witten-Bell escape mass."""
    def __init__(self, task):
        n = task["ntrain"]
        x = task["x"][:n].argmax(-1).tolist()
        y = task["y"][:n].argmax(-1).tolist()
        self.k = task["y"].shape[-1]
        self.levels = []
        active = [(i, t) for i, row in enumerate(x) for t in range(len(row))]
        for depth in range(len(x[0]) + 1):
            counts = defaultdict(Counter)
            for i, t in active:
                counts[tuple(x[i][t+1-depth:t+1])][y[i][t]] += 1
            level = {key: c for key, c in counts.items() if sum(c.values()) > 1}
            if not level:
                break
            self.levels.append(level)
            active = [(i, t) for i, t in active if t >= depth and
                      tuple(x[i][t+1-depth:t+1]) in level]

    def predict(self, history):
        p = np.full(self.k, 1.0 / self.k)
        for depth, level in enumerate(self.levels):
            if depth > len(history):
                break
            counts = level.get(tuple(history[-depth:]) if depth else ())
            if not counts:
                break
            p *= len(counts)
            for token, count in counts.items():
                p[token] += count
            p /= sum(counts.values()) + len(counts)
        return p


def generate(task, length, seed):
    """Sample new symbols starting from the final training segment."""
    model = _Context(task)
    n, vocab = task["ntrain"], task["private"]["vocab"]
    history = task["x"][n-1].argmax(-1).tolist()
    history.append(int(task["y"][n-1, -1].argmax()))
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(length):
        token = int(rng.choice(len(vocab), p=model.predict(history)))
        history.append(token)
        out.append(vocab[token])
    return "".join(out)


def compact(name, task):
    n = task["ntrain"]
    x, y = task["x"], task["y"]
    out = np.zeros(y[n:].shape, np.float32)
    if name == "symbol":
        model = _Context(task)
        for i, row in enumerate(x[n:].argmax(-1).tolist()):
            for t in range(len(row)):
                out[i, t] = np.log(model.predict(row[:t+1]))
    elif name in ("image", "series"):
        from sklearn.model_selection import GridSearchCV
        from sklearn.svm import SVC
        flat = x.reshape(len(x), -1)
        labels = y[:n, -1].argmax(-1)
        # Compare default regularization and the single-error cost of n
        # on a geometric scale. Both gamma rules are fitted inside folds.
        model = GridSearchCV(SVC(kernel="rbf"),
                             {"C": [1., np.sqrt(n), float(n)], "gamma": ["scale", "auto"]})
        model.fit(flat[:n], labels)
        out[:, -1] = model.decision_function(flat[n:])
    else:
        raise ValueError(name)
    return out
