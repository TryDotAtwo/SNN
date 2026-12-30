# SPDX-License-Identifier: Apache-2.0
"""Private FSDD working data. Only meta and aggregate metrics may be exported."""
import io
import itertools
import urllib.request
import zipfile

import numpy as np
from scipy.io import wavfile
from scipy.signal import stft, istft

FS, W, H = 8000, 256, 128
# Approximately one channel per equivalent rectangular bandwidth.
erb = 21.4 * np.log10(1 + .00437 * np.fft.rfftfreq(W, 1 / FS))
BANDS = np.eye(len(np.unique(erb.astype(int))), dtype=np.float32)[
    np.unique(erb.astype(int), return_inverse=True)[1]]
B = BANDS.shape[1]


def _read(normalize):
    urls = ("https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/refs/tags/v1.0.10",
            "https://api.github.com/repos/Jakobovski/free-spoken-digit-dataset/zipball/v1.0.10")
    for url in urls:
        try:
            with urllib.request.urlopen(url, timeout=90) as response:
                archive = zipfile.ZipFile(io.BytesIO(response.read()))
            break
        except (OSError, zipfile.BadZipFile):
            if url == urls[-1]:
                raise
    people = {}
    with archive:
        for path in sorted(archive.namelist()):
            if "/recordings/" not in path or not path.endswith(".wav"):
                continue
            d, key, index = path.rsplit("/", 1)[1][:-4].split("_")
            rate, a = wavfile.read(io.BytesIO(archive.read(path)))
            if rate != FS or a.ndim != 1:
                raise ValueError("Unexpected audio format")
            if not np.issubdtype(a.dtype, np.signedinteger):
                raise ValueError("Expected signed PCM")
            a = a.astype(np.float32) / (1 + np.iinfo(a.dtype).max)
            if not normalize:
                people.setdefault(key, {})[int(d), int(index)] = a
                continue
            a -= a.mean()
            rms = np.sqrt(np.mean(a*a))
            if not rms > 0:
                raise ValueError("Empty audio")
            people.setdefault(key, {})[int(d), int(index)] = a / rms
    expected = set(itertools.product(range(10), range(50)))
    if len(people) != 6 or any(set(p) != expected for p in people.values()):
        raise ValueError("Unexpected FSDD release")
    return [list(p.items()) for p in people.values()]


def _spec(a):
    # Frame i ends at (i+1)*H, exclusive. Left and final padding support OLA.
    return stft(np.pad(a, (H, H)), fs=FS, nperseg=W, noverlap=H,
                boundary=None, padded=True)[2].T


def _speech(pool, rng):
    for items in pool:
        rng.shuffle(items)
        for i in range(0, len(items), 5):
            sounds, labels, digits = [], [], []
            for (digit, _), audio in items[i:i+5]:
                if digits:
                    gap = int(rng.integers(H, W+1))
                    sounds.append(np.zeros(gap, np.float32))
                    labels.append(np.full(gap, 10))
                sounds.append(audio)
                labels.append(np.full(len(audio), digit))
                digits.append(digit)
            z = _spec(np.concatenate(sounds))
            target = np.pad(np.concatenate(labels), (0, len(z)*H-sum(map(len, sounds))),
                            constant_values=10)[::H]
            yield z, np.eye(11, dtype=np.float32)[target], digits


def _separation(pool, rng, aligned=False):
    for items in pool:
        rng.shuffle(items)
    for left, right in zip(pool[::2], pool[1::2]):
        for (_, a), (_, b) in zip(left, right):
            if rng.integers(2):
                a, b = b, a
            # Positive onset difference and at least one overlapping sample.
            offset = int(rng.integers(1, len(a)))
            if aligned: offset=0  # consume the same draw to preserve paired mixtures
            n = max(len(a), offset+len(b))
            refs = np.stack([np.pad(a, (0, n-len(a))),
                             np.pad(b, (offset, n-offset-len(b)))])
            powers = np.abs(np.stack([_spec(s) for s in refs]))**2 @ BANDS
            total = powers.sum(axis=0)
            target = np.divide(powers[0], total, out=np.full_like(total, .5),
                               where=total > 0)
            yield _spec(refs.sum(axis=0)), target, (refs, min(len(a)-offset, len(b))/n)


def load(name, seed, aligned=False):
    build = {"speech": _speech, "separation": _separation}[name]
    if aligned:
        if name!="separation": raise ValueError("alignment applies only to mixtures")
        build=lambda pool,rng: _separation(pool,rng,True)
    rng = np.random.default_rng(seed)
    pool = _read(name == "separation")
    rng.shuffle(pool)
    rows = list(build(pool[:4], rng))
    ntrain = len(rows)
    rows.extend(build(pool[4:], rng))
    n, t = len(rows), max(len(z) for z, _, _ in rows)
    x = np.zeros((n, t, B+1), np.float32)
    y = np.zeros((n, t, rows[0][1].shape[1]), np.float32)
    mask = np.zeros((n, t), bool)
    private = []
    for i, (z, target, aux) in enumerate(rows):
        length = len(z)
        x[i, :length, :B] = np.log1p(np.abs(z)**2 @ BANDS / np.finfo(np.float32).eps)
        x[i, :length, B] = np.arange(1, length+1)*H/FS
        y[i, :length] = target
        mask[i, :length] = True
        private.append(aux if name == "speech" else (z, *aux))
    return dict(x=x, y=y, mask=mask, ntrain=ntrain,
                family="step_class" if name == "speech" else "regression",
                private=dict(test=private[ntrain:], episodes=private, seed=int(seed)),
                meta=dict(source="FSDD v1.0.10", sample_rate=FS, hop_samples=H,
                          window_samples=W, bands=B, train_speakers=4, test_speakers=2))


def compact(name, task):
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    from sklearn.preprocessing import StandardScaler
    x, y, valid, n = (task[k] for k in ("x", "y", "mask", "ntrain"))
    # Current spectrum, its change and prefix statistics, all causal.
    prior = np.pad(x[:, :-1], ((0, 0), (1, 0), (0, 0)))
    mean = x.cumsum(axis=1) / np.arange(1, x.shape[1]+1, dtype=np.float32)[None, :, None]
    f = np.concatenate((x, x-prior, mean, np.broadcast_to(x[:, :1], x.shape)), axis=-1)
    a = f[:n][valid[:n]]
    b = y[:n][valid[:n]]
    scaler = StandardScaler().fit(a)
    cls = name == "speech"
    model = (MLPClassifier if cls else MLPRegressor)(
        hidden_layer_sizes=(f.shape[-1], f.shape[-1]),
        random_state=task["private"]["seed"] % (2**32))
    model.fit(scaler.transform(a), b.argmax(1) if cls else b)
    test = scaler.transform(f[n:][valid[n:]])
    result = np.zeros_like(y[n:])
    result[valid[n:]] = np.log(np.maximum(model.predict_proba(test), np.finfo(np.float32).tiny)) if cls else model.predict(test)
    return result


def _distance(ref, est):
    row = list(range(len(est)+1))
    for a in ref:
        new = [row[0]+1]
        for j, b in enumerate(est):
            new.append(min(row[j+1]+1, new[-1]+1, row[j]+int(a != b)))
        row = new
    return row[-1]


def _sdr(ref, est):
    r = ref.astype(np.float64)
    e = est.astype(np.float64)
    r -= r.mean(axis=1, keepdims=True)
    e -= e.mean(axis=1, keepdims=True)
    projection = r * ((r*e).sum(1) / (r*r).sum(1))[:, None]
    eps = np.finfo(float).eps
    return float(np.mean(10*np.log10(np.maximum((projection**2).sum(1), eps)
                                     / np.maximum(((e-projection)**2).sum(1), eps))))


def metrics(name, task, pred):
    n = task["ntrain"]
    if pred.shape != task["y"][n:].shape:
        raise ValueError("Expected test outputs only")
    scores = []
    for p, valid, aux in zip(pred, task["mask"][n:], task["private"]["test"]):
        p = p[valid]
        if not np.isfinite(p).all():
            raise ValueError("Nonfinite prediction")
        if name == "speech":
            decoded = [k for k, _ in itertools.groupby(p.argmax(1)) if k != 10]
            scores.append((_distance(aux, decoded), len(aux), decoded == aux))
        else:
            z, refs, overlap = aux
            m = np.clip(p, 0, 1) @ BANDS.T
            est = np.stack([istft((z*w).T, fs=FS, nperseg=W, noverlap=H,
                                  boundary=True)[1][:refs.shape[1]] for w in (m, 1-m)])
            base = _sdr(refs, refs.sum(axis=0, keepdims=True))
            best = max(_sdr(refs, est), _sdr(refs, est[::-1]))
            scores.append((best-base, best, base, overlap))
    if name == "speech":
        edits, digits, matches = np.sum(scores, axis=0)
        return dict(digit_error_rate=float(edits/digits), exact_match=float(matches/len(scores)))
    return dict(zip(("si_sdri_db", "si_sdr_db", "mixture_si_sdr_db", "overlap_fraction"),
                    map(float, np.mean(scores, axis=0))))
