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


ARCHIVE={
    'Wafer':(11198387,1000,6164,152,2),
    'ItalyPowerDemand':(11197656,67,1029,24,2),
    'TwoPatterns':(11198356,1000,4000,128,4),
    'StarLightCurves':(11198308,1000,8236,1024,3),
    'Trace':(11198344,100,100,275,4),
    'Lightning7':(11197706,70,73,319,7),
}


def archive(name,cache):
    zid,n,m,length,classes=ARCHIVE[name]

    def split(blob,size):
        x=np.empty((size,length),'f')
        labels=[]
        with io.TextIOWrapper(io.BytesIO(blob), encoding='utf-8-sig') as f:
            if not any(s.strip().lower()=='@data' for s in f):
                raise ValueError('missing data section')
            for s in f:
                if not s.strip() or s.lstrip().startswith('#'): continue
                row,label=s.strip().rsplit(':',1)
                values=row.split(',')
                if len(values)!=length or len(labels)>=size: raise ValueError('shape mismatch')
                x[len(labels)]=values; labels.append(label.strip())
        if len(labels)!=size or not np.isfinite(x).all(): raise ValueError('bad series')
        return x,labels
    failures=[]
    urls=[f'https://www.timeseriesclassification.com/aeon-toolkit/{name}.zip',
          f'https://zenodo.org/records/{zid}/files/{name}.zip',
          f'https://zenodo.org/records/{zid}/files/{name}_{{}}.ts?download=1']
    for idx,url in enumerate(urls):
        try:
            parts=['TRAIN','TEST']
            if '{}' in url:
                files=[acquire(url.format(p),cache/(name+'_'+p+'.ts')) for p in parts]
                raw=[pair[0] for pair in files]
                digest=[pair[1] for pair in files]
            else:
                blob,digest=acquire(url,cache/(name+str(idx)+'.zip'))
                with zipfile.ZipFile(io.BytesIO(blob)) as f:
                    members={Path(k).name.lower():k for k in f.namelist()}
                    raw=[f.read(members[(name+'_'+p+'.ts').lower()]) for p in parts]
            a,b=split(raw[0],n); c,d=split(raw[1],m)
            codes,yi=np.unique(b,return_inverse=True)
            mapping={k:i for i,k in enumerate(codes)}
            if len(codes)!=classes or set(d)-mapping.keys(): raise ValueError('class mismatch')
            return (np.vstack((a,c)),np.r_[yi,[mapping[k] for k in d]],n,
                    dict(url=url,sha256=digest,labels=codes.tolist(),dataset=name))
        except (OSError,ValueError,KeyError,zipfile.BadZipFile) as exc:
            failures.append(str(exc)[:100])
    raise RuntimeError((name,failures))


def records(name, seed, cache='inputs'):
    cache=Path(cache)
    if name in ARCHIVE: return archive(name,cache)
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
