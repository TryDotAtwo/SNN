"""Private host-side N-MNIST preparation. See events.md before use."""
import hashlib
import os
from pathlib import Path, PurePosixPath
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np


_SOURCES = {
    "train": ("39c25547-014b-4137-a934-9d29fa53c7a0", "20959b8e626244a1b502305a9e6e2031"),
    "test": ("05a4d654-7e03-4c15-bdfa-9bb2bcbea494", "69ca8762b2fe404d9b9bad1103e97832"),
}
_SIDE = 34
_POOL = _SIDE // 2
_D = 2 * _POOL**2
_T = 3 * _SIDE
_US = 300000


def _check(path, expected):
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest() == expected



def _author_bundle(root):
    # Public distribution linked by the dataset author. Accept the nested
    # official archives only if their contents agree with the Tonic checksums.
    url = ("https://www.dropbox.com/scl/fo/essikchxlxcqyx9dab5ed/"
           "AFS2ocTOzK2GJinP-4krJ7w?rlkey=swvhmpuetmlgfe7q7nst6ol39&e=1&dl=1")
    import shutil
    with tempfile.TemporaryFile(dir=root) as download:
        with urlopen(url,timeout=120) as response:
            shutil.copyfileobj(response,download)
        with ZipFile(download) as archive:
            for split,(_,expected) in _SOURCES.items():
                member=next((m for m in archive.namelist() if
                            PurePosixPath(m).name.lower()==split+".zip"),None)
                if member is None: raise ValueError("author bundle layout")
                with tempfile.NamedTemporaryFile(dir=root,delete=False) as temp:
                    target=Path(temp.name)
                    with archive.open(member) as data: shutil.copyfileobj(data,temp)
                if not _check(target,expected):
                    target.unlink()
                    raise ValueError("author archive checksum")
                target.replace(root/(split+".zip"))


def _archive(split):
    key, expected = _SOURCES[split]
    root = Path(os.environ.get("NMNIST_DIR", "nmnist"))
    root.mkdir(parents=True, exist_ok=True)
    path = root / (split + ".zip")
    if path.exists():
        if not _check(path, expected):
            raise ValueError(f"Unexpected N-MNIST archive at {path}")
        return path
    urls = [
        f"https://data.mendeley.com/public-files/datasets/468j46mzdv/files/{key}/file_downloaded",
        f"https://data.mendeley.com/public-api/datasets/468j46mzdv/files/{key}/content",
    ]
    if os.getenv("NMNIST_MIRROR"):
        urls.append(os.environ["NMNIST_MIRROR"].rstrip("/") + "/" + path.name)
    for url in urls:
        try:
            with tempfile.NamedTemporaryFile(dir=root, delete=False) as tmp:
                part = Path(tmp.name)
                try:
                    with urlopen(url, timeout=60) as src:
                        for block in iter(lambda: src.read(1 << 20), b""):
                            tmp.write(block)
                finally:
                    tmp.close()
            if not _check(part, expected):
                raise ValueError("archive checksum mismatch")
            part.replace(path)
            return path
        except (OSError, ValueError) as exc:
            error = exc
        finally:
            if "part" in locals():
                part.unlink(missing_ok=True)
    _author_bundle(root)
    return path


def decode(data):
    a = np.frombuffer(data, np.uint8).reshape(-1, 5).astype(np.int64)
    overflow = a[:, 1] == 240
    us = ((a[:, 2] & 127) << 16) | (a[:, 3] << 8) | a[:, 4]
    us += np.cumsum(overflow) * 8192
    ev = np.column_stack((a[:, :2], a[:, 2] >> 7, us))[~overflow]
    if np.any(ev[:, :2] >= _SIDE) or np.any(ev[:, 3] > np.iinfo(np.uint32).max):
        raise ValueError("Invalid N-MNIST coordinates or timestamp")
    if np.any(np.diff(ev[:, 3]) < 0):
        ev = ev[np.argsort(ev[:, 3], kind="stable")]
    return ev.astype(np.uint32)


def _sample(z, split, count, rng):
    bins = [[] for _ in range(10)]
    for member in z.namelist():
        p = PurePosixPath(member)
        if (p.suffix.lower() == ".bin" and p.stem.isdecimal()
                and p.parent.parent.name.lower() == split and p.parent.name in "0123456789"
                and len(p.parent.name) == 1):
            bins[int(p.parent.name)].append(member)
    selected = []
    for label, files in enumerate(bins):
        if len(files) < count:
            raise ValueError(f"Insufficient {split} files for digit {label}")
        selected.extend((label, str(f)) for f in rng.choice(sorted(files), count, replace=False))
    rng.shuffle(selected)
    return selected


def load(name="events", seed=0):
    if name != "events":
        raise ValueError(name)
    # Official 6:1 train/test allocation in complete, class-balanced groups.
    groups = min(1_000_000, ((1 << 30) - 1) // (4 * _D)) // (_T * 70)
    n = groups * 70
    x = np.zeros((n, _T, _D), np.float32)
    y = np.zeros((n, _T, 10), np.float32)
    mask = np.zeros((n, _T), bool)
    mask[:, -1] = True
    raw, ids = [], []
    tail = 0
    for split, count, stream in zip(("train", "test"), (6 * groups, groups),
                                    np.random.SeedSequence(seed).spawn(2)):
        with ZipFile(_archive(split)) as z:
            for label, member in _sample(z, split, count, np.random.default_rng(stream)):
                i = len(raw)
                ev = decode(z.read(member))
                raw.append(ev)
                ids.append(member)
                u, v, p, t = ev.T
                tick = np.minimum(t.astype(np.int64) * _T // _US, _T - 1)
                tail += int(np.count_nonzero(t >= _US))
                cell = (p * _POOL + v // 2) * _POOL + u // 2
                np.add.at(x[i], (tick, cell), 1)
                y[i, -1, label] = 1
    return dict(x=x, y=y, mask=mask, ntrain=60 * groups, family="end_class",
                private=dict(events=raw, members=ids),
                meta=dict(dataset="N-MNIST", seed=int(seed), ticks=n * _T,
                          events=sum(map(len, raw)), tail_events=tail, x_bytes=x.nbytes,
                          nominal_us=_US, train_per_digit=6 * groups, test_per_digit=groups))


def compact(name, task):
    """Static spatial RBF SVM. All nonterminal scores are zero."""
    from sklearn.svm import SVC
    from sklearn.preprocessing import normalize

    if name != "events":
        raise ValueError(name)
    n = task["ntrain"]
    spatial = normalize(np.sqrt(task["x"].sum(axis=1)))
    model = SVC(kernel="rbf", gamma="scale")
    model.fit(spatial[:n], task["y"][:n, -1].argmax(axis=1))
    scores = np.zeros_like(task["y"][n:])
    scores[:, -1] = model.decision_function(spatial[n:])
    return scores


def reverse_bins(task):
    """Offline order ablation for a fresh training and evaluation pass."""
    return dict(task, x=task["x"][:, ::-1].copy(),
                meta=dict(task["meta"], ablation="reverse_bins_offline"))
