"""Train the paired SNNs on delayed choice and record exact time interactions."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from network import HIDDEN,train,scores,save
from scenes import B,NF,T
from delayed import BIN,START,SUFFIX
from analysis import read,write,bootstrap_sd

R=998
W=10*R
MODELS=['joint','acute','cut','local','spatial','onebit']
MAIN=('surrey',1,1)


def account(d,name,counts):
    assert counts.shape==(16000,W) and counts.max()<=HIDDEN*BIN
    # Even after adding two bins, the signed 32-bit accumulator suffices.
    assert 2*HIDDEN*BIN<np.iinfo(np.int32).max
    v=counts.reshape(-1,4,10,R)
    probe=[]
    for j,z in enumerate(v):
        first=z[0].astype('i4')-z[2].astype('i4')
        second=z[1].astype('i4')-z[3].astype('i4')
        mixed=first-second
        # Buffering, the acoustic scene and the STFT cannot leak later words.
        if np.any(mixed[:2]) or np.any(z[0,:2]!=z[1,:2]) or np.any(z[2,:2]!=z[3,:2]):
            raise ValueError('speech influenced the cue-only region before arrival')
        effects=(first!=0)|(second!=0)
        rec=dict(block=j,nonadditive=int(np.count_nonzero(mixed)),
                 l1=int(np.abs(mixed).sum(dtype='i8')),maxabs=int(np.max(np.abs(mixed))))
        for t in range(10):
            rec[f'cue{t}']=int(effects[t].sum())
            rec[f'mixed{t}']=int((mixed[t]!=0).sum())
        probe.append(rec)
    write(d/(name+'-counts.csv'),probe)
    # Raw measurements, independent from the paired summary.
    np.savez_compressed(d/(name+'-counts.npz'),counts=counts)
    print('INTEGER',d.name,name,'any',sum(v['nonadditive']>0 for v in probe),
          'last',sum(v['mixed9']>0 for v in probe),flush=True)


def study(build,d,arms):
    for name in arms:
        if name!='acute':
            train(build,d,name)
        model,mask=('joint',25) if name=='acute' else (name,31)
        counts=np.empty((16000,W),dtype='u4')
        z,ns,_=scores(build,d,model,mask,counts=counts)
        save(d,name,z,ns)
        account(d,name,counts)
        del counts


def test_fold(d,arms,table,paired):
    fold=int(d.name)
    with (d/'test.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==16000
    col=lambda key:np.array([int(v[key]) for v in rows])
    assert np.array_equal(col('row'),np.arange(len(rows)))
    assert np.array_equal(col('cue'),(np.arange(len(rows))%4)//2)
    assert np.array_equal(col('flip'),np.arange(len(rows))%2)
    y,other=col('target'),col('other')
    assert np.array_equal(y, np.where(col('cue')==0,col('left'),col('right')))
    assert np.array_equal(y.reshape(-1,4),other.reshape(-1,4)[:,[1,0,3,2]])
    assert np.array_equal(y.reshape(-1,4),other.reshape(-1,4)[:,[2,3,0,1]])
    assert (y!=other).all()
    assert (col('a')==2*fold).all() and (col('b')==2*fold+1).all()
    samples=np.memmap(d/'test.u8',mode='r',dtype='u1').reshape(-1,4,T,NF)
    assert np.array_equal(samples[:,0,:BIN],samples[:,1,:BIN])
    assert np.array_equal(samples[:,2,:BIN],samples[:,3,:BIN])
    assert not samples[:,:,BIN:START].any()
    assert np.array_equal(samples[:,:2,START:],samples[:,2:,START:])
    est=col('cue')==col('cue_est')
    intact=np.maximum(col('len_a'),col('len_b'))<=SUFFIX
    props={}
    for m in arms:
        scores_,pred,ns=read(d,m)
        i=np.arange(len(pred))
        diff=scores_[i,y].astype(float)-scores_[i,other]
        choice=(diff>0)|((diff==0)&(y<other))
        quadrant=diff.reshape(-1,4).sum(1)
        counts=None
        if m in ('joint','acute','cut'):
            with (d/(m+'-counts.csv')).open() as f:
                counts=list(csv.DictReader(f))
            assert len(counts)==len(rows)//4
        props[m]=dict(hit=pred==y,other=pred==other,select=choice,pred=pred,ns=ns,
                      tie=diff==0,interaction=quadrant,snn=counts)
    room=np.array([v['room'] for v in rows])
    cross=col('cross')
    noise=col('noise')
    rep=col('rep')
    for r in ('bbc','surrey'):
        for c in (0,1):
            for n in (0,1):
                idx=np.flatnonzero((room==r)&(cross==c)&(noise==n))
                g=idx[::4]//4
                assert np.array_equal(idx.reshape(-1,4),4*g[:,None]+np.arange(4))
                assert np.array_equal(rep[idx],np.repeat(np.arange(50),40))
                for m,z in props.items():
                    def q(k):
                        return z[k][idx].reshape(-1,4)
                    h=q('hit')
                    sel=q('select')
                    pair=sel[:,:2]&sel[:,2:]
                    exact=h[:,:2]&h[:,2:]
                    pred=q('pred')
                    rec=dict(fold=fold,room=r,cross=c,noise=n,model=m,n=len(idx),
                             ok=int(h.sum()),other=int(q('other').sum()),choice=int(sel.sum()),
                             ties=int(q('tie').sum()),cue_bit_ok=int(est[idx].sum()),
                             both10=int(exact.sum()),both2=int(pair.sum()),
                             all10=int(h.all(1).sum()),all2=int(sel.all(1).sum()),
                             switches=int((pred[:,:2]!=pred[:,2:]).sum()),
                             no_cut=int(intact[idx].sum()),ok_no_cut=int(h.ravel()[intact[idx]].sum()),
                             choice_no_cut=int(sel.ravel()[intact[idx]].sum()),
                             p50_us=np.median(q('ns'))/1000,p95_us=np.percentile(q('ns'),95)/1000,
                             nonadditive='',first_speech='',last_speech='',median_nonzero='',
                             both2_without_mixing='')
                    if z['snn'] is not None:
                        def measure(k):
                            return np.array([int(z['snn'][j][k]) for j in g])
                        mixed=measure('nonadditive')
                        rec.update(nonadditive=int((mixed!=0).sum()),first_speech=int((measure('mixed2')>0).sum()),
                                   last_speech=int((measure('mixed9')>0).sum()),
                                   median_nonzero=float(np.median(mixed)),
                                   both2_without_mixing=int((sel.all(1)&(mixed==0)).sum()))
                    table.append(rec)
                for a,b in [('joint','acute'),('joint','cut'),('joint','local'),('joint','spatial'),
                            ('joint','onebit'),('onebit','local'),('spatial','local')]:
                    if a not in arms or b not in arms:
                        continue
                    diff=lambda key:(props[a][key][idx].astype(float)-props[b][key][idx]).reshape(50,40).mean(1)
                    paired.setdefault((r,c,n,a,b),[]).append((diff('hit'),diff('select')))


def report(root,out,folds,arms):
    out.mkdir(exist_ok=True,parents=True)
    table=[]
    paired={}
    for fold in folds:
        test_fold(root/str(fold),arms,table,paired)
    write(out/'delayed.csv',table)
    values=[]
    for (r,c,n,a,b),v in paired.items():
        x,z=zip(*v)
        values.append(dict(room=r,cross=c,noise=n,first=a,second=b,delta10=np.mean(x),
                           sd10=bootstrap_sd(x),delta2=np.mean(z),sd2=bootstrap_sd(z)))
    write(out/'delayed-pairs.csv',values)
    for arm in arms:
        sel=[s for s in table if s['model']==arm and (s['room'],s['cross'],s['noise'])==MAIN]
        print(arm,[(s['ok'],s['choice'],s['all2'],s['nonadditive']) for s in sel],
              *[sum(s[k] for s in sel) for k in ['ok','choice','all10','all2','switches','cue_bit_ok']])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['study','report'])
    p.add_argument('data',type=Path)
    p.add_argument('--build',type=Path,default=Path('build'))
    p.add_argument('--out',type=Path,default=Path('delayed-report'))
    p.add_argument('--folds',nargs='+',type=int,default=[0,1,2])
    p.add_argument('--arms',nargs='+')
    a=p.parse_args()
    if a.mode=='report':
        report(a.data,a.out,a.folds,a.arms or MODELS)
    else:
        for fold in a.folds:
            study(a.build.resolve(),a.data.resolve()/str(fold),a.arms or ['joint','acute','cut'])
