"""Frozen crossover and silence interventions on a held-out late-address stream."""
import argparse
from pathlib import Path
import csv
import os
import numpy as np
from evaluate import base
from query import NF,T,K,SEED,QUERY,DELAYS,generate
from witness import profile,read_counts
from residual import fisher
from paired import write,load


def raw(d,part):
    return np.memmap(d/(part+'.u8'),dtype='u1',mode='r').reshape(-1,T,NF)


def seen(d,pairs):
    tags=set()
    for part in ('train','valid','test'):
        x=raw(d,part)
        for m in load(d/(part+'.csv'))[::4]:
            if int(m['delay'])==max(DELAYS) and int(m['remote']):
                frame=x[int(m['row']),0,pairs[:,0]]
                tags.add((int(m['address']),np.packbits(frame>0).tobytes(),
                          np.packbits(frame==1).tobytes()))
    return tags


def replay(build,d,model,frames,ports,width):
    base.CLASSES=2
    # The previous memory-mapped input supplies only allocation dimensions.
    # The public single-example path feeds every record from frames.
    base.labels=lambda *_:np.zeros(len(frames),dtype='u1')
    c=np.empty((len(frames),width),np.uint32)
    y,ns,_=base.scores(build,d,model,31,frames=np.ascontiguousarray(frames),
                       counts=c,export_graph=False)
    a=c.reshape(len(c),10,-1)[:,6:,:][:,:,ports]
    assert a.max()<=np.iinfo(np.uint16).max
    return a.astype(np.uint16),y,ns


def channels(x,pairs,cells):
    x=x/cells
    delta=x[:,:2].sum(1)-x[:,2:].sum(1)
    physical=abs(delta).argmax(1)
    n=np.arange(len(x))
    table=np.empty(pairs.size,int)
    table[pairs]=np.arange(pairs.size).reshape(pairs.shape)
    j=table[physical]//2
    b=(delta[n,physical]<0).astype(int)
    return physical,j,b

def features(x,pairs,cells,j):
    return x[np.arange(len(x)),:,pairs[j,0]]/cells[pairs[j,0],None]


def apply(w,bias,x,pos,b):
    return (((x*w[pos]).sum(1)+bias[pos])>0).astype(int)^b


def table(rows):
    return np.array([[int(r[k]) for k in ('target','address','flip','new','load')] for r in rows]).T


def run(d,build,shape,out):
    out.mkdir(exist_ok=True,parents=True)
    pairs=np.loadtxt(d/'ports.txt',skiprows=1,dtype=int)
    gap=max(DELAYS)
    keys=seen(d,pairs)
    rng=np.random.default_rng(np.random.SeedSequence(SEED).spawn(5)[-1])
    generate(out,pairs,rng,'test',K,keys,delays=[gap],placements=[1])
    test=raw(out,'test')
    truth,address,flip,fresh,loadk=table(load(out/'test.csv'))
    trainmeta=load(d/'train.csv')
    ix=np.array([i for i,r in enumerate(trainmeta)
                 if int(r['delay'])==gap and int(r['remote'])])
    train=raw(d,'train')[ix]
    y,train_addr,train_b,*_=table([trainmeta[i] for i in ix])
    native=profile(shape,'joint')
    split=profile(shape,'blocks')
    assert np.array_equal(native['cells'],split['cells'])
    assert np.array_equal(native['degree'],split['degree'])
    ports=np.arange(NF)*len(native)//NF
    same=split['component'][ports[pairs[:,0]]]==split['component'][ports[pairs[:,1]]]
    cells=native['cells'][ports].astype(float)
    width=len(native)*10
    edge_count=int(native['degree'].sum())
    summary=[]
    for model in ('joint','blocks'):
        edge=np.fromfile(d/model/'weights.f32le',dtype='<f4')[-edge_count:]
        assert len(edge)==edge_count and np.isfinite(edge).all() and np.max(edge)<=1.5
        print('UNIT_ROUTES',model,edge_count,float(edge.min()),float(edge.max()),flush=True)
        with np.load(d/(model+'-late-weights.npz')) as z:
            old_w,old_bias=z['weight'],z['bias']
        for graph in ('joint','blocks'):
            if graph=='blocks':
                os.environ['SNN_PARTITION']=str((shape/'partition.txt').resolve(strict=True))
            else:
                os.environ.pop('SNN_PARTITION',None)
            def observe(batch):
                return replay(build,d,model,batch,ports,width)
            if graph==model:
                pre=read_counts(d,model,'train')[ix,6:,:][:,:,ports]
            else:
                pre,_,_=observe(train)
            after,logits,ns=observe(test)
            slot,key,b=channels(after,pairs,cells)
            ts,tk,tb=channels(pre,pairs,cells)
            assert np.array_equal(ts,pairs[train_addr,1]) and np.array_equal(tb,train_b)
            assert np.array_equal(slot,pairs[address,1]) and np.array_equal(b,flip)
            # Silence is a diagnostic intervention. It receives the very
            # same decoded question externally, after the causal rollout.
            def silence(x):
                assert np.array_equal(x[::2,:QUERY],x[1::2,:QUERY])
                z=x[::2].copy()
                z[:,QUERY:]=0
                a,_,_=observe(z)
                return np.repeat(a,2,axis=0)
            pre0=silence(train)
            after0=silence(test)
            data=dict(logits=logits,ns=ns,address=address,challenge=b,target=truth,
                      load=loadk,new=fresh,within=same[address].astype('u1'))
            outcomes=dict(native=logits.argmax(1))
            for mode,a,c in [('sound',pre,after),('silence',pre0,after0)]:
                first=features(a,pairs,cells,tk)
                second=features(c,pairs,cells,key)
                outcomes[mode+'_fixed']=apply(old_w,old_bias,second,2+b,b)
                weights=[]
                for i in [0,1]:
                    mask=tb==i
                    weights.append(fisher(first[mask],(y^tb)[mask]))
                w,intercept=map(np.array,zip(*weights))
                outcomes[mode+'_refit']=apply(w,intercept,second,b,b)
                for field,x in [('fitted',w),('bias',intercept),('train',first),('test',second)]:
                    data[mode+'_'+field]=x
            for name,pred in outcomes.items():
                data[name]=pred
                for subset,mask in [('all',fresh>=0),('new',fresh==1),
                                    ('new-cross',(fresh==1)&~same[address]),
                                    ('new-within',(fresh==1)&same[address])]:
                    if not mask.any():
                        continue
                    hit=(pred==truth)[mask].reshape(-1,4)
                    summary.append(dict(model=model,graph=graph,decoder=name,subset=subset,
                                        n=hit.size,correct=int(hit.sum()),full=int(hit.all(1).sum()),
                                        both=int((hit[:,:2]&hit[:,2:]).sum()),
                                        wrong=int((~hit[:,:2]&~hit[:,2:]).sum()),
                                        accuracy=hit.mean()))
            np.savez_compressed(out/(model+'-'+graph+'.npz'),**data)
            write(out/'summary.csv',summary)
            print('CROSS',model,graph,len(test),fresh.sum(),flush=True)
    print('CROSS_READY')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('build',type=Path)
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--shape',type=Path,default=Path('.'))
    args=p.parse_args()
    run(args.data.resolve(),args.build.resolve(),args.shape.resolve(),args.out.resolve())
