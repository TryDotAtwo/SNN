"""Separate retention, interaction and output. Traces stay in private scratch."""
import argparse
from pathlib import Path
import csv
import numpy as np
from paired import load, write


def read_counts(d,arm,part='test'):
    x=np.load(d/f'{arm}-{part}-counts.npy',mmap_mode='r')
    return x.reshape(len(x),10,-1)


def profile(shape_dir,arm):
    return np.genfromtxt(shape_dir/(arm+'-shape.csv'),delimiter=',',names=True,dtype=np.int64)


def trace(d,fold,arm,root):
    rows=load(d/'test.csv')
    c=read_counts(d,arm)
    assert len(rows)==len(c) and len(c)%4==0
    shape=profile(root,arm)
    assert np.array_equal(shape['roi'],np.arange(c.shape[2]))
    port=np.arange(140)*len(shape)//140
    undriven=np.ones(len(shape),bool)
    undriven[port]=False
    query=(d/'ports.txt').is_file()
    if query:
        pairs=np.loadtxt(d/'ports.txt',skiprows=1,dtype=int)
        owners=shape['component'][port]
        p=np.bincount(owners)
        r=owners[pairs[:,0]]==owners[pairs[:,1]]
        print('PORTS',arm,'same_partition',int(r.sum()),len(r),'random',int(p@(p-1)),
              int(p.sum()*(p.sum()-1)),'port_counts',p.tolist())
        inverse=np.empty(len(port),dtype=np.int64)
        inverse[pairs]=np.arange(len(pairs))[:,None]
    saved=load(d/(arm+'-test.csv'))
    yhat=np.array([int(v['pred']) for v in saved]).reshape(-1,4)
    y=np.array([int(v['target']) for v in rows]).reshape(-1,4)
    assert np.all(y==np.asarray([0,1,1,0]))
    outcome=yhat==y
    details=[]
    probe=[]
    for q,m in enumerate(rows[::4]):
        # Independent examples, evaluated from rest in random order.
        z=c[4*q:4*q+4]
        a,b,u,v=z
        assert np.array_equal(a[:6],b[:6]) and np.array_equal(u[:6],v[:6]), 'acausal counts'
        remembered=(a!=u)|(b!=v)
        requested=(a!=b)|(u!=v)
        joint=remembered & requested
        mixed=a.astype(np.int32)-b-u+v
        overlap=joint.any()
        common=int((mixed!=0).sum())
        late=remembered[6:]
        info=dict(fold=fold,arm=arm,condition=m['condition'],block=q,
                  history=int(remembered[:6].any()),tail=int(remembered[5].any()),
                  late=int(late.any()),late_away=int(late[:,undriven].any()),
                  query_visible=int(requested.any()),meet=int(overlap),mixed=int(common>0),
                  active_early_late_pairs=int((a[6:]!=u[6:]).any())+int((b[6:]!=v[6:]).any()),
                  interactions=common,mass=int(np.abs(mixed).sum()),count_meet=int(joint.sum()),
                  correct=int(outcome[q].sum()),full=int(outcome[q].all()),
                  both=int((outcome[q,:2]&outcome[q,2:]).sum()),
                  wrong=int((~outcome[q,:2]&~outcome[q,2:]).sum()))
        if query:
            # An external decoder sees only the same regional bin counts as
            # the linear head, the static map and fixed timing. No activity
            # mask, address, gap or bit from the generator is an argument.
            ans, key, old, challenge, onset, physical=unpack(z[:,:,port],shape['cells'][port],pairs,inverse)
            bit=int(m['address'])
            possible=bool(int(m['remote'])==0 or r[bit])
            if not possible and overlap:
                raise RuntimeError('cross-component dependence')
            ok=ans==y[q]
            info.update(address=bit,load=int(m['load']),new=int(m['new']),
                        possible=int(possible),delay=int(m['delay']),remote=int(m['remote']),
                        decoded=int(ok.sum()),decoded_full=int(ok.all()),
                        known_port=int((physical==pairs[bit,int(m['remote'])]).sum()),
                        right_key=int((key==bit).sum()),
                        stored=int((old[:,bit]==[0,0,1,1]).sum()),
                        claim=int((challenge==[0,1,0,1]).sum()),
                        onset=int((onset==(20-int(m['delay']))).sum()))
            for j,t in enumerate(ans):
                probe.append(dict(row=q*4+j,pred=int(t),time_ns=-1,score0=1-2*int(t),score1=2*int(t)-1))
        details.append(info)
    if probe:
        write(d/f'{arm}-external-test.csv',probe)
    return details


def unpack(raw,cells,pairs,inverse):
    # Map to regional rates using the physical cell count. Multiplying by
    # the common bin duration or readout gain does not affect comparisons.
    rate=raw/cells
    early=rate[:,:6].reshape(len(raw),3,2,-1).sum(axis=2)[:,:,pairs[:,0]]
    onset=20*(early[:,2].sum(axis=1)>early[:,0].sum(axis=1))
    stored=np.where((onset==0)[:,None],early[:,0]<early[:,1],early[:,1]<early[:,2])
    delta=rate[:,6:8].sum(1)-rate[:,8:].sum(1)
    where=np.abs(delta).argmax(1)
    idx=np.arange(len(where))
    key=inverse[where]
    challenge=delta[idx,where]<0
    return stored[idx,key]^challenge,key,stored,challenge,onset,where


def aggregate(items,keys,path):
    sets={}
    for row in items:
        key=tuple(row[k] for k in keys)
        sets.setdefault(key,[]).append(row)
    results=[]
    for key,group in sets.items():
        row=dict(zip(keys,key),quartets=len(group))
        for metric in group[0]:
            if metric in ('fold','arm','block','condition','address','load','new','delay','remote','possible'):
                continue
            row[metric]=sum(z[metric] for z in group)
        results.append(row)
    write(path,results)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--shape',type=Path,default=Path('.'))
    p.add_argument('--folds',nargs='+',type=int,default=[0,1,2])
    p.add_argument('--arms',nargs='+',default=['joint','blocks'])
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    data=[]
    for arm in args.arms:
        for fold in args.folds:
            data+=trace(args.root/str(fold),fold,arm,args.shape)
    write(args.out/'evidence.csv',data)
    aggregate(data,['arm','condition'],args.out/'witness.csv')
    if 'possible' in data[0]:
        aggregate(data,['arm','condition','possible'],args.out/'within.csv')
        aggregate(data,['arm','condition','load'],args.out/'loads.csv')
        aggregate(data,['arm','condition','new'],args.out/'heldout.csv')
    else:
        aggregate(data,['fold','arm','condition'],args.out/'panels.csv')
