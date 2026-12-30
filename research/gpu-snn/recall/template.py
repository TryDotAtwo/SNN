"""Recover a speaker template at the end of the cue or the silent gap."""
import argparse
import csv
import sys
from pathlib import Path
import numpy as np
import torch
import compact
import summarize
import receiver
from paired import load
from witness import profile,read_counts


def primary(d,part):
    rows=load(d/(part+'.csv'))
    n=sum(r['condition']=='mix' for r in rows)
    assert n and all(v['condition']=='mix' for v in rows[:n])
    return rows[:n]


def recording(d,part,n):
    return np.memmap(d/(part+'.u8'),mode='c',dtype='u1',shape=(n,100,2*compact.BANDS))


@torch.no_grad()
def template(model,frames,cue):
    # Run the references and mixtures in disjoint calls to a frozen encoder.
    all_z=[]
    for j in range(0,len(frames),compact.BATCH):
        x=frames[j:j+compact.BATCH]
        if cue:
            channels=torch.from_numpy(x[:,:40,::2].copy())[:,None]
        else:
            y=torch.from_numpy(x[:,60:].copy())
            channels=torch.stack([y[:,:,::2],y[:,:,1::2]],1)
        z=channels.transpose(2,3).contiguous().float().log1p()
        h=model.center(model.encoder(z.flatten(0,1)).mean(-1))
        all_z.append(h.reshape(len(x),channels.shape[1],compact.BANDS))
    return torch.cat(all_z).numpy().astype(float)


def fit(x,z,test):
    # np.linalg.lstsq with rcond=None uses machine precision scaled by
    # shape. A minimum-norm solution does not need a tuned ridge penalty.
    cx,cz=x.mean(0),z.mean(0)
    beta,_,rank,_=np.linalg.lstsq(x-cx,z-cz,rcond=None)
    return (test-cx)@beta+cz,int(rank)


def analyze(root,f):
    d=root/'trials'/str(f)
    tr=primary(d,'train')
    te=primary(d,'test')
    raw=recording(d,'train',len(tr))
    # Use each distinct training prefix once. No matching across test rows.
    unique=np.unique(raw[:,:40].reshape(len(raw),-1),axis=0,return_index=True)[1]
    selected=raw[unique]
    test=recording(d,'test',len(te))
    model=receiver.compact(d)
    z=template(model,selected,True)[:,0]
    late=template(model,test,False)
    labels=np.array([int(row['target']) for row in te])
    people,ends=summarize.endpoints(np.array([int(v['pair']) for v in te[::4]]))
    same=np.array([int(v['same_group']) for v in te[::4]],dtype=bool)
    stats={}
    def project(name,x,t):
        guess,rank=fit(x,z,t)
        score=-np.mean((guess[:,None,:]-late)**2,axis=2)
        assert np.isfinite(score).all()
        hit=(score.argmax(1)==labels).reshape(-1,4)
        # Only aggregate correct counts leave this function.
        counts=np.column_stack((hit.sum(1),
                         (hit[:,:2]&hit[:,2:]).sum(1),
                         (~hit[:,:2]&~hit[:,2:]).sum(1),hit.all(1)))
        for group,ix in [('all',np.ones(len(hit),bool)),('same',same)]:
            local=counts[ix]
            lost=np.zeros((people,5),dtype=np.int64)
            for side in ends[ix].T:
                np.add.at(lost[:,0],side,4)
                np.add.at(lost[:,1:],side,local)
            stats[name,group]=(np.r_[local.size,local.sum(0)],lost,len(x),rank)
    def averaged(values):
        return np.log1p(values[:,:40,::2].astype(float)).mean(1)
    project('spectrum',averaged(selected),averaged(test))
    for arm in ['joint','blocks']:
        size=profile(root,arm)['cells']
        ports=np.arange(2*compact.BANDS)*len(size)//(2*compact.BANDS)
        away=np.ones(len(size),bool)
        away[ports]=False
        # Retrospective read-only access to the original observations.
        train=read_counts(d,arm,'train')
        evaluation=read_counts(d,arm,'test')
        assert len(train)==len(tr) and len(evaluation)>=len(te)
        for title,index in [('active',3),('gap',5)]:
            x=train[unique,index,:]/(10*size)
            t=evaluation[:len(te),index,:]/(10*size)
            name=arm+'-'+title
            project(name,x,t)
            project(name+'-away',x[:,away],t[:,away])
    return stats


def run(root):
    panels=[analyze(root,f) for f in range(3)]
    writer=csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(['fold','arm','group','n','correct','both','wrong','full',
                     'accuracy','omit_low','omit_high','examples','rank',
                     'vs_partition','difference_low','difference_high'])
    def pooled(panel,key):
        parts=[p[key] for p in panel]
        total=sum(v[0] for v in parts)
        deleted=total[None,:]-np.concatenate([v[1] for v in parts])
        assert total[1]==total[0]//2+total[2]-total[3] and (deleted[:,0]>0).all()
        return total,total[1]/total[0],deleted[:,1]/deleted[:,0]
    for fold,group in [(str(i),[v]) for i,v in enumerate(panels)]+[('all',panels)]:
        for key in panels[0]:
            name,subset=key
            total,acc,omitted=pooled(group,key)
            extra=['']*3
            if name.startswith('joint-'):
                _,acc2,omitted2=pooled(group,(name.replace('joint-','blocks-'),subset))
                delta=omitted-omitted2
                extra=[acc-acc2,delta.min(),delta.max()]
            meta=group[0][key][2:] if len(group)==1 else ['','']
            writer.writerow([fold,name,subset,*total,acc,omitted.min(),omitted.max(),*meta,*extra])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    opt=p.parse_args()
    torch.set_num_threads(1)
    run(opt.root.resolve())
