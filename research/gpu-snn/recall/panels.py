"""Build the cross-session trial panels in private scratch. Do not export signals."""
from itertools import combinations
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import struct
import sys
import time

import numpy as np
from scipy.signal import fftconvolve
from vidtimit import read

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'acoustic'))
from scenes import F, H, NF, T, IOSR, get, surrey, geometry

# Longest two equal whole-bin fragments with at least one blank bin.
BINS=10
LEN=(BINS-1)//2*(T//BINS)
SAMPLES=H*LEN
BANDS=NF//2
WINDOW=((H+BANDS-1)//BANDS)*2*BANDS
W=np.hanning(WINDOW+1)[:-1]
W/=np.linalg.norm(W)
GAIN=(1-np.sin(np.pi/6))/(1+np.sin(np.pi/6))
CONDITIONS=('mix','flat','separate','room')


def source(x):
    start=(len(x)-SAMPLES)//2
    if start<0:
        raise ValueError('short source')
    segment=x[start:start+SAMPLES]
    y=segment-segment.mean()
    rms=np.sqrt(y@y/len(y))
    if not rms>0 or not np.isfinite(rms):
        raise ValueError('invalid source')
    return y/rms


def stft(x):
    frames=np.lib.stride_tricks.sliding_window_view(np.pad(x,(WINDOW-H,0)),WINDOW)[::H]
    assert frames.shape==(LEN,WINDOW)
    return np.fft.rfft(frames*W,axis=1)[:,1:]


def render(x,h):
    z=stft(x)
    norm=np.sqrt((np.abs(z)**2).mean(axis=0))
    flat=np.divide(z,norm,out=np.zeros_like(z),where=norm!=0)
    # Entries are indexed by source position and then microphone.
    # For a stationary linear mixture, summing STFTs commutes with mixing.
    return {'mix':((z,z*GAIN),(z*GAIN,z)),
            'flat':((flat,flat*GAIN),(flat*GAIN,flat)),
            'separate':((z,0*z),(0*z,z)),
            'room':tuple(tuple(stft(fftconvolve(x,h[a,:,e])[:SAMPLES])
                                for e in [0,1]) for a in [0,2])}


def packet(a,b=None):
    def ear(e):
        z=a[e] if b is None else a[e]+b[e]
        m=np.sqrt((np.abs(z.reshape(LEN,BANDS,-1))**2).mean(axis=-1))
        return np.rint(255*m/(1+m)).astype('u1')
    return np.stack((ear(0),ear(1)),axis=-1).reshape(LEN,NF)


def groups(speakers):
    result=[[] for _ in range(3)]
    for category in sorted({v['sex'] for v in speakers}):
        same=[v for v in speakers if v['sex']==category]
        same.sort(key=lambda v:hashlib.sha256(v['id'].encode()).digest())
        for k,v in enumerate(same):
            result[k%len(result)].append(v['i'])
    assert len(set().union(*map(set,result)))==len(speakers)==sum(map(len,result))
    return result


def panel(root,panels,index,h,speakers,seen):
    people=panels[index]
    data=root/'panels'/str(index)
    data.mkdir(exist_ok=True,parents=True)
    sample={}
    for i in people:
        info=speakers[i]
        assert i==info['i'] and [u['session'] for u in info['files']]==[1]*6+[2]*2+[3]*2
        assert [u['sentence'] for u in info['files'][:2]]==['sa1','sa2']
        for j in (0,1,6,7,8,9):
            w=source(read(root/'private',i,j))
            key=hashlib.sha256(w.tobytes()).digest()
            if key in seen:raise ValueError('duplicate segment')
            seen.add(key)
            sample[i,j]=render(w,h)
    pairs=list(combinations(people,2))
    m=len(pairs)*2*4*4
    out=np.memmap(data/'test.u8',mode='w+',dtype='u1',shape=(len(CONDITIONS)*m,T,NF))
    out[:]=0
    t0=time.perf_counter()
    n=0
    with (data/'test.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('row target condition pair same_group prompt visit repeat cue flip'.split())
        for scene in CONDITIONS:
            for q,(a,b) in enumerate(pairs):
                for early in [0,1]:
                    start=[packet(sample[k,early][scene][0]) for k in [a,b]]
                    for late in [6,7,8,9]:
                        end=[packet(sample[u,late][scene][0],sample[v,late][scene][1])
                             for u,v in [(a,b),(b,a)]]
                        for p in [0,1]:
                            for side in [0,1]:
                                out[n,:LEN]=start[p]
                                out[n,T-LEN:]=end[side]
                                writer.writerow([n,p^side,scene,q,int(speakers[a]['sex']==speakers[b]['sex']),
                                                 early,2+(late-6)//2,(late-6)%2,p,side])
                                n+=1
    assert len(out)==n
    view=out.reshape(-1,4,T,NF)
    assert np.array_equal(view[:,0,:LEN],view[:,1,:LEN]) and np.array_equal(view[:,2,:LEN],view[:,3,:LEN])
    assert np.array_equal(view[:,:2,T-LEN:],view[:,2:,T-LEN:]) and not view[:,:,LEN:-LEN].any()
    out.flush()
    info=dict(voices=len(people),pairs=len(pairs),mix=m,total=n,prep_s=time.perf_counter()-t0,
              distinct_early=int(np.sum((view[:,0,:LEN]!=view[:,2,:LEN]).any(axis=(1,2)))),
              distinct_late=int(np.sum((view[:,0,-LEN:]!=view[:,1,-LEN:]).any(axis=(1,2)))))
    (data/'panel.json').write_text(json.dumps(info,indent=2)+'\n')
    print('PANEL',index,info,flush=True)
    return data


def split(root,panels,f):
    d=root/'trials'/str(f)
    d.mkdir(parents=True,exist_ok=True)
    labels=[]
    for stage,offset in [('train',1),('valid',2),('test',0)]:
        p=panels[(f+offset)%len(panels)]
        meta=json.loads((p/'panel.json').read_text())
        if stage=='test':
            for ext in ('csv','u8'):
                dest=d/('test.'+ext)
                if not dest.exists():os.link(p/dest.name,dest)
                assert dest.samefile(p/dest.name)
            continue
        rows=meta['mix']
        x=np.memmap(p/'test.u8',mode='r',dtype='u1',shape=(rows,T,NF))
        x.tofile(d/(stage+'.u8'))
        with (p/'test.csv').open() as fin,(d/(stage+'.csv')).open('w',newline='') as fout:
            reader=csv.reader(fin)
            w=csv.writer(fout)
            w.writerow(next(reader)); y=[]
            for _ in range(rows):
                r=next(reader);assert r[2]=='mix';w.writerow(r);y.append(int(r[1]))
            labels.append(np.asarray(y,dtype='u1'))
    n,m=map(len,labels)
    with (d/'train.bin').open('wb') as out:
        out.write(struct.pack('<8sIIII',b'SHDBIN01',n+m,T,NF,2))
        np.concatenate(labels).tofile(out)
        for stage in ['train','valid']:
            np.memmap(d/(stage+'.u8'),mode='r',dtype='u1').tofile(out)
    (d/'valid.ids').write_text(''.join(str(i)+'\n' for i in range(n,n+m)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);root=p.parse_args().root.resolve()
    speakers=json.loads((root/'private'/'index.json').read_text())['speakers']
    assert len(speakers)==43
    assert len({u['sha256'] for s in speakers for u in s['files']})==len(speakers)*10
    panels=groups(speakers)
    get(f'https://raw.githubusercontent.com/IoSR-Surrey/IoSR_ListeningRoom_BRIRs/{IOSR}/IoSR_ListeningRoom_BRIRs_MATLAB/angle_0.0.mat',root/'surrey.mat')
    h=surrey(root);geometry(h)
    seen=set()
    files=[panel(root,panels,k,h,speakers,seen) for k in range(len(panels))]
    for k in range(len(files)): split(root,files,k)
    print('SPEAKER_PANELS_READY',flush=True)


if __name__=='__main__':
    main()
