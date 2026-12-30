"""Generate spatial binding scenes on the research host. No waveform export."""
from itertools import combinations
from pathlib import Path
import argparse
import csv
import hashlib
import io
import json
import struct
import time
import zipfile
import urllib.request

import numpy as np
from scipy.io import wavfile, loadmat
from scipy.signal import fftconvolve, resample_poly
from math import gcd

FSDD = "26eb9aaf76e81b692f806f9140c2d2777410d7a1"
BBC = "c88a293ed81f4aa820bcbc4138f951552819e001"
IOSR = "d36af1bbd0f4083a9f9ee678ff8f499044e851a7"
F = 8000
H = 112                  # 14 ms
T = 100
N = H * T
L = 2 * H                # two 50%-overlapping hops
B = 14
NF = 5 * B * 2
W = np.hanning(L + 1)[:-1]
W = (W / np.linalg.norm(W)).astype('f')
# A unit-norm Fourier atom has a Cauchy bound sqrt(L) for unit frame RMS.
# Two unit-power sources plus equal-power noise give reference RMS 2.
# This is a reference, not a universal amplitude bound. Report clipping.
GAIN = 255.0 / (2 * np.sqrt(L))


def get(url, destination):
    if destination.exists():
        return
    part = destination.with_suffix('.part')
    with urllib.request.urlopen(url, timeout=90) as reader, part.open('wb') as out:
        while block := reader.read(1024*1024):
            out.write(block)
    part.replace(destination)


def obtain(d):
    d.mkdir(exist_ok=True, parents=True)
    get(f'https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/{FSDD}', d/'digits.zip')
    for a in ['+030', '+000', '-030']:
        get(f'https://raw.githubusercontent.com/bbc/bbcrd-brirs/{BBC}/ambix-configs/irs/BBCRD_LR_M{a}.wav', d/f'm{a}.wav')
    base = f'https://raw.githubusercontent.com/IoSR-Surrey/IoSR_ListeningRoom_BRIRs/{IOSR}'
    get(base+'/IoSR_ListeningRoom_BRIRs_MATLAB/angle_0.0.mat', d/'surrey.mat')
    get(base+'/IoSR_ListeningRoom_BRIR.pdf', d/'surrey.pdf')


def read_speech(d):
    waves = {}
    hashes = {}
    with zipfile.ZipFile(d/'digits.zip') as archive:
        files = [f for f in archive.namelist() if '/recordings/' in f and f.endswith('.wav')]
        speakers = sorted({Path(f).stem.split('_')[1] for f in files})
        assert len(speakers) == 6
        for f in sorted(files):
            digit, who, rep = Path(f).stem.split('_')
            key = (speakers.index(who), int(digit), int(rep))
            fs, x = wavfile.read(io.BytesIO(archive.read(f)))
            assert fs == F and x.ndim == 1 and key not in waves
            h = hashlib.sha256(x.tobytes()).hexdigest()
            if h in hashes and hashes[h][0] != key[0]:
                raise ValueError('identical waveform shared between voices')
            hashes[h] = key
            y = x.astype('d') - x.mean()
            assert np.isfinite(y).all() and np.dot(y, y) > 0
            waves[key] = np.asarray(y / np.sqrt(np.mean(y*y)), dtype='f')
    assert len(waves) == 6*10*50
    return waves


def bank(ir, rate):
    # ir indexed by position, time and ear. One constant *per room*.
    h = np.asarray(ir, dtype='d')
    assert h.ndim == 3 and h.shape[0] == 3 and h.shape[2] == 2
    k = gcd(F, rate)
    h = resample_poly(h, F//k, rate//k, axis=1)
    h /= np.sqrt((h*h).sum(axis=1).mean())
    return h.astype('f')


def bbc(d):
    x = [wavfile.read(d/f'm{a}.wav') for a in ['+030', '+000', '-030']]
    assert len({v[0] for v in x}) == 1
    return bank([v[1] for v in x], x[0][0])


def surrey(d):
    from surrey import read
    return bank(*read(loadmat(d/'surrey.mat', squeeze_me=True, struct_as_record=False)))


def geometry(h):
    p = np.argmax(np.abs(h), axis=1)
    delta = p[:,1] - p[:,0]
    print("DIRECT_PEAKS", p.tolist(), flush=True)
    # Independent, fixed sign check before any recognition.
    if not (delta[0] > 0 and delta[-1] < 0):
        raise ValueError('check BRIR orientation and direct peak')
    return dict(peaks=p.tolist(), lag_at_8k=delta.tolist(), taps=h.shape[1],
                energy=(h*h).sum(1).tolist())


def messages(y):
    """Either microphone can run this with a single channel.
    The first frame ends at hop 1. There is no lookahead past hop 100.
    """
    assert y.shape[0] == N
    v = np.pad(y, ((H,0),(0,0)))
    v = np.lib.stride_tricks.sliding_window_view(v, L, axis=0)[::H]
    z = np.fft.rfft(v * W, axis=-1)[...,1:].reshape(T, y.shape[-1], B, -1)
    energy = np.sqrt(np.mean(np.square(np.abs(z)), axis=-1))
    # Lower of two centre frequencies per band, independently of signal.
    c = z[..., (z.shape[-1]-1)//2]
    vals = np.stack((energy, c.real, -c.real, c.imag, -c.imag), axis=-1)
    values = vals.transpose(0,2,3,1).reshape(T,-1)
    return np.rint(GAIN * values).clip(0,255).astype('u1')


def path_response(s, common, h, moving):
    if moving:
        # Linear interpolation at emission time. Tail reflections use the
        # source position when that sample was emitted, not when it arrived.
        u = np.minimum(np.arange(len(s)) / (common-1), 1).astype('f') * 2
        coeff = np.stack((np.maximum(1-u,0), 1-np.abs(1-u), np.maximum(u-1,0)))
        parts = fftconvolve((coeff*s)[:,:,None], h, axes=1)
        # Reverse the *positions* of this same source, not its time axis.
        anti = fftconvolve((coeff[::-1]*s)[:,:,None], h, axes=1)
        return np.stack((parts.sum(0), anti.sum(0)))
    return fftconvolve(s[None,:,None], h[::2], axes=1)


def clean_pair(a, b, h, moving):
    common = min(len(a),len(b))
    result = np.zeros((2,N,2), dtype='f')
    for i, s in enumerate([a,b]):
        p = path_response(s, common, h, moving)[::1-2*i]
        n = min(N, p.shape[1])
        result[:,:n] += p[:,:n]
    return result


def noisy(clean, maxlen, noise_seed):
    n = min(N,maxlen)
    noise = np.random.default_rng(noise_seed).standard_normal((N,2)).astype('f')
    noise *= np.sqrt(np.mean(clean[:,:n]**2) / np.mean(noise[:n]**2))
    return clean + noise[None,:,:]


def digits(a, b, r):
    rng = np.random.default_rng([a,b,r])
    base = np.arange(10)
    while True:
        other = rng.permutation(10)
        if np.all(base != other):
            return other


def blocks(speakers, reps, all_conditions, rooms):
    pairs = list(combinations(speakers,2))
    if not all_conditions:
        n = len(pairs)*len(reps)*10
        assert n % 4 == 0
        # Exactly balanced allocation independent of word labels and test.
        order = np.random.default_rng([*speakers, min(reps)]).permutation(n) % 4
        conditions = iter(order)
    for a,b in pairs:
        for r in reps:
            mapping = digits(a,b,r)
            for i,j in enumerate(mapping):
                k = None if all_conditions else int(next(conditions))
                for room,h in rooms.items():
                    for moving in (0,1) if all_conditions else (k//2,):
                        yield (a,b,r,i,int(j),room,h,moving,
                               (0,1) if all_conditions else (k%2,))


def produce(folder, name, wav, plan, expected):
    target = folder/(name+'.u8')
    mem = np.memmap(target,mode='w+',dtype='u1',shape=(expected,T,NF))
    n, clip, total, tails, lengths = 0,0,0,0,[]
    times = []
    with (folder/(name+'.csv')).open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow('row a b rep anchor room cross noise flip left right len_a len_b'.split())
        for a,b,r,i,j,room,h,moving,which in plan:
            x, y = wav[a,i,r], wav[b,j,r]
            u, v = len(x), len(y)
            clean = clean_pair(x, y, h, moving)
            for noise in which:
                signal = noisy(clean,max(u,v),[a,b,r,i,2]) if noise else clean
                for flip, (c1,c2) in enumerate(((i,j),(j,i))):
                    start = time.perf_counter_ns()
                    m = messages(signal[flip])
                    times.append(time.perf_counter_ns()-start)
                    if n == 0:
                        assert np.array_equal(m, np.column_stack([messages(signal[flip,:,q:q+1])
                            for q in [0,1]]).reshape(T,2,-1).transpose(0,2,1).reshape(T,NF))
                    mem[n] = m
                    writer.writerow([n,a,b,r,i,room,moving,noise,flip,c1,c2,u,v])
                    clip += np.count_nonzero(m == 255)
                    total += np.count_nonzero(m)
                    tails += int(max(u,v)>N)
                    lengths.append(min(u,v)/max(u,v))
                    n += 1
    assert n == expected
    mem.flush()
    return dict(rows=n, saturated=int(clip), nonzero=int(total), truncated_dry=tails,
                mean_overlap=float(np.mean(lengths)), median_encoding_us=float(np.median(times)/1000),
                p95_encoding_us=float(np.percentile(times,95)/1000),
                sha256=hashlib.sha256(mem).hexdigest())


def labels(folder, name):
    with (folder/(name+'.csv')).open() as f:
        return np.array([int(row.get('target',row['left'])) for row in csv.DictReader(f)],dtype='u1')


def dataset(folder, fold, waves, rooms):
    folder.mkdir(exist_ok=True, parents=True)
    held = [2*fold, 2*fold+1]
    seen = sorted(set(range(6))-set(held))
    meta = {'test_voices':held,'geometry':{k:geometry(h) for k,h in rooms.items()}}
    for name, ix, reps, rows in [('train',seen,range(5,50),5400),
                                  ('valid',seen,range(5),600),('test',held,range(50),8000)]:
        plan = blocks(ix, reps, name=='test', rooms if name=='test' else {'bbc':rooms['bbc']})
        meta[name] = produce(folder,name,waves,plan,rows)
        print('ENCODED',fold,name,meta[name],flush=True)
    y,z = labels(folder,'train'),labels(folder,'valid')
    with (folder/'train.bin').open('wb') as out:
        out.write(struct.pack('<8sIIII',b'SHDBIN01',len(y)+len(z),T,NF,10))
        np.concatenate([y,z]).tofile(out)
        for key in ('train','valid'):
            np.memmap(folder/(key+'.u8'),mode='r',dtype='u1').tofile(out)
    (folder/'valid.ids').write_text(''.join(f'{i}\n' for i in range(len(y),len(y)+len(z))))
    (folder/'data.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--folds',nargs='+',type=int,default=[0,1,2])
    opts=p.parse_args()
    obtain(opts.data)
    if opts.out:
        waves=read_speech(opts.data)
        rooms={'bbc':bbc(opts.data),'surrey':surrey(opts.data)}
        for fold in opts.folds:
            dataset(opts.out/str(fold),fold,waves,rooms)
