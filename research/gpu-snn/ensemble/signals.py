# SPDX-License-Identifier: Apache-2.0
"""Non-personal temporal data. External arrays are never packaged with results."""
import io
import hashlib
import urllib.request
import zipfile
from pathlib import Path
import numpy as np


def acquire(source, cache):
    path=Path(cache)
    if not path.exists():
        with urllib.request.urlopen(source,timeout=90) as response:
            data=response.read()
        path.parent.mkdir(exist_ok=True,parents=True)
        path.write_bytes(data)
    data=path.read_bytes()
    return data,hashlib.sha256(data).hexdigest()


def records(name, seed, cache='inputs'):
    cache=Path(cache)
    if name=='control':
        url='https://archive.ics.uci.edu/static/public/139/synthetic+control+chart+time+series.zip'
        blob,digest=acquire(url,cache/'control.zip')
        with zipfile.ZipFile(io.BytesIO(blob)) as f:
            key=next(k for k in f.namelist() if k.endswith('synthetic_control.data'))
            x=np.loadtxt(io.BytesIO(f.read(key)),dtype='f')
        if x.shape!=(600,60): raise ValueError('unexpected control-chart layout')
        y=np.arange(len(x))//100
        rng=np.random.default_rng(seed)
        train,test=np.split(np.stack([rng.permutation(np.where(y==c)[0])
                                for c in np.unique(y)]),2,axis=1)
        train=rng.permutation(train.ravel())
        test=rng.permutation(test.ravel())
        order=np.r_[train,test]
        return x[order],y[order],len(train),dict(url=url,sha256=digest,indices=order.tolist())
    if name=='ford':
        source='https://raw.githubusercontent.com/hfawaz/cd-diagram/master/FordA/FordA_{}.tsv'
        files=[]; meta=[]
        for split in ('TRAIN','TEST'):
            url=source.format(split)
            blob,digest=acquire(url,cache/('ford_'+split+'.tsv'))
            files.append(np.loadtxt(io.BytesIO(blob),dtype='f'))
            meta.append(dict(url=url,sha256=digest))
        raw=np.vstack(files)
        if (len(files[0]),len(files[1]),raw.shape[1])!=(3601,1320,501):
            raise ValueError('unexpected sensor layout')
        return raw[:,1:],np.unique(raw[:,0],return_inverse=True)[1],len(files[0]),meta
    # Local adapter on the experiment machine, using an explicit supplied split.
    with np.load(name,allow_pickle=False) as f:
        x,y,n=f['x'],f['y'],int(f['ntrain'])
        if x.ndim!=2 or y.shape!=(len(x),) or not 0<n<len(x):
            raise ValueError('one row per record and an explicit train/test boundary required')
        code=np.unique(y[:n])
        yi=np.searchsorted(code,y)
        if set(y)-set(code): raise ValueError('unseen label')
        return x.astype('f'),yi,n,dict(source='user supplied',ntrain=n)


def normalize(x,n):
    mean=float(x[:n].mean(dtype='d'))
    scale=float(x[:n].std(dtype='d')) or 1.
    if not np.isfinite(x).all(): raise ValueError('nonfinite samples')
    return np.ascontiguousarray((x-mean)/scale,dtype='f'),[mean,scale]


def parameters(warps,ticks,seed):
    # First w warps keep their identity for any larger model.
    if warps<1 or ticks<1: raise ValueError('empty graph')
    weights=[]; polarity=[]; leak=[]
    for stream in np.random.SeedSequence(seed).spawn(warps):
        rng=np.random.default_rng(stream)
        a=rng.permuted(np.tile([1.,-1.],(16,8)),axis=1)/np.sqrt(16)
        # Native row-major A fragment, half2 words.
        weights.append(a.reshape(2,8,2,4,2).transpose(1,3,2,0,4).ravel())
        polarity.append(rng.permutation(np.tile([1.,-1.],64)))
        tau=np.geomspace(1,ticks,128)
        leak.append(rng.permutation(np.exp(-1/tau)))
    return (np.array(weights,'e'), np.array(polarity,'f'),np.ones((warps,128),'f'),
            np.array(leak,'f'),np.full(3,1/2,'f'))


def contrasts(warps):
    # Same weights and drive. The intact path always has one scalar return.
    return [s for s in range(1,warps+1) if warps%s==0]
