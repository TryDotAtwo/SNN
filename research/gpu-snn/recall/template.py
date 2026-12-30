"""Recover a speaker template at the end of the cue or the silent gap."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
import compact
import summarize
import receiver
from paired import load,write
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


def analyze(root,f,folder,records,outputs,mode):
    d=root/'trials'/str(f)
    tr=primary(d,'train')
    te=primary(d,'test')
    raw=recording(d,'train',len(tr))
    # One occurrence per training prefix. No indexing by speaker identity.
    unique=np.unique(raw[:,:40].reshape(len(raw),-1),axis=0,return_index=True)[1]
    selected=raw[unique]
    test=recording(d,'test',len(te))
    model=receiver.compact(d)
    z=template(model,selected,True)[:,0]
    late=template(model,test,False)
    labels=np.array([int(row['target']) for row in te])
    with (folder/'test.csv').open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(te[0]))
        w.writeheader()
        w.writerows(te)

    def project(name,x,t):
        guess,rank=fit(x,z,t)
        score=-np.mean((guess[:,None,:]-late)**2,axis=2)
        assert np.isfinite(score).all()
        pred=score.argmax(1)
        records.append(dict(fold=f,name=name,examples=len(x),features=x.shape[1],
                            rank=rank,n=len(t),correct=int((pred==labels).sum())))
        with (folder/(name+'-test.csv')).open('w',newline='') as out:
            w=csv.writer(out)
            w.writerow(['row','pred','time_ns','score0','score1'])
            for i,u in enumerate(score):
                w.writerow([i,int(pred[i]),-1,*u.tolist()])
        outputs.append(name)

    def averaged(raw):
        return np.log1p(raw[:,:40,::2].astype(float)).mean(1)
    project('spectrum',averaged(selected),averaged(test))
    for arm in ['joint','blocks']:
        size=profile(root,arm)['cells']
        ports=np.arange(2*compact.BANDS)*len(size)//(2*compact.BANDS)
        away=np.ones(len(size),bool)
        away[ports]=False
        for tag in mode:
            data=d if tag=='original' else root/'restore'/str(f)
            train=read_counts(data,arm,'train')
            evaluation=read_counts(data,arm,'test')
            assert len(train)==len(tr) and len(evaluation)>=len(te)
            for title,index in [('active',3),('gap',5)]:
                x=train[unique,index,:]/(10*size)
                t=evaluation[:len(te),index,:]/(10*size)
                name=arm+'-'+tag+'-'+title
                project(name,x,t)
                project(name+'-away',x[:,away],t[:,away])
            # Reuse existing predictions from the ordinary head.
            name=arm+'-'+tag+'-native'
            rows=load(data/(arm+'-test.csv'))[:len(te)]
            with (folder/(name+'-test.csv')).open('w',newline='') as out:
                w=csv.DictWriter(out,fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            outputs.append(name)


def run(root,mode):
    target=root/'template'
    target.mkdir(exist_ok=True)
    fits=[]
    totals={}
    cases=[]
    with TemporaryDirectory() as tmp:
        for f in range(3):
            folder=Path(tmp)/str(f)
            folder.mkdir()
            arms=[]
            analyze(root,f,folder,fits,arms,mode)
            if f==0: names=arms
            else: assert names==arms
            summarize.accumulate(folder,names,totals)
            y=np.asarray([int(v['target']) for v in load(folder/'test.csv')])
            for name in names:
                hit,delta,_,_=summarize.predictions(folder,name,y)
                mask=hit@np.array([1,2,4,8])
                for j,(value,m) in enumerate(zip(mask,delta.sum(1))):
                    cases.append(dict(fold=f,arm=name,block=j,hit_mask=value,D=m))
    sens,diff=[],[]
    for key,pieces in totals.items():
        summarize.summarize(key,pieces,names,sens,diff)
    for file,rows in [('fits',fits),('cases',cases),('sensitivity',sens),('differences',diff)]:
        write(target/(file+'.csv'),rows)
    for v in sens:
        if v['same_group']=='all':
            print('TEMPLATE',v['arm'],v['n'],*[round(v[k],6) for k in
                  ('accuracy','both','wrong','full','accuracy_min','accuracy_max')],flush=True)
    print('TEMPLATE_READY',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--original-only',action='store_true')
    opt=p.parse_args()
    torch.set_num_threads(1)
    run(opt.root.resolve(),['original'] if opt.original_only else ['original','restored'])
