"""Paired descriptive analysis. The two orderings are NEVER independent draws."""
from pathlib import Path
import argparse
import csv
import json
import numpy as np

from scenes import N

BASE = ['joint','acute','cut','stereo','mono','spatial','local']
MAIN = ('surrey',1,1)


def read(d,arm,part='test'):
    with (d/(arm+'-'+part+'.csv')).open() as f:
        values = list(csv.DictReader(f))
    if any(int(z['row'])!=j for j,z in enumerate(values)):
        raise ValueError('score order')
    scores = np.array([[v['score'+str(i)] for i in range(10)] for v in values],dtype='f')
    pred = np.array([int(v['pred']) for v in values])
    ns = np.array([int(v['time_ns']) for v in values])
    assert (scores.argmax(1)==pred).all() and np.isfinite(scores).all()
    return scores, pred, ns


def write(path,records):
    if not records:
        return
    with path.open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def bootstrap_sd(matrix):
    # Within each fixed pair of talkers resample repetition blocks. Under
    # Rubin's Bayesian bootstrap on n observed blocks, the normalized
    # weights are Dirichlet(1,...,1), Var(sum(w*b))=mean((b-mean(b))^2)/(n+1).
    # The three fixed folds enter with equal mass. No new talkers are sampled.
    return float(np.sqrt(sum(np.var(v)/(len(v)+1) for v in matrix))/len(matrix))


def results(d, arms, pairs, interactions, prefix=()):
    with (d/'test.csv').open() as f:
        rows=list(csv.DictReader(f))
    fold = int(d.name)
    assert len(rows)==8000
    col = lambda key: np.array([int(x[key]) for x in rows])
    left, right, rep = map(col,('left','right','rep'))
    intact = np.maximum(col('len_a'),col('len_b'))<=N
    assert (left!=right).all() and np.array_equal(left[::2],right[1::2])
    assert np.array_equal(left[1::2],right[::2])
    assert np.array_equal(col('flip'),np.arange(len(rows))%2)
    assert np.array_equal(col('row'),np.arange(len(rows)))
    assert (col('a')==2*fold).all() and (col('b')==2*fold+1).all()
    room=np.array([x['room'] for x in rows])
    cross,noise=map(col,('cross','noise'))
    props = {}
    for name in arms:
        logits, pred, ns = read(d,name)
        assert len(pred)==len(rows)
        j=np.arange(len(rows))
        diff=logits[j,left]-logits[j,right]
        props[name]=dict(hit=pred==left,other=pred==right,selected=(diff>0)|((diff==0)&(left<right)),
                         tie=diff==0, pred=pred, margin=diff, ns=ns)
    for r in ('bbc','surrey'):
        for c in (0,1):
            for n in (0,1):
                idx=np.flatnonzero((room==r)&(cross==c)&(noise==n))
                assert len(idx)==1000 and (idx[::2]+1==idx[1::2]).all()
                assert np.array_equal(rep[idx],np.repeat(np.arange(50),20))
                group = dict(fold=fold,room=r,cross=c,noise=n)
                for name, values in props.items():
                    pred, m, a, b, choice, t, ties = (values[k][idx] for k in
                        ['pred','margin','hit','other','selected','ns','tie'])
                    pairmargin=m[::2]+m[1::2]
                    comp = dict(**group,model=name,n=len(idx),correct=int(a.sum()),
                        other=int(b.sum()),outside=int((~a & ~b).sum()),pair_choice=int(choice.sum()),
                        ties=int(ties.sum()),answer_changed=int((pred[::2]!=pred[1::2]).sum()),
                        both10=int((a[::2]&a[1::2]).sum()),both2=int((choice[::2]&choice[1::2]).sum()),
                        assignment_wins=int((pairmargin>0).sum()),assignment_ties=int((pairmargin==0).sum()),
                        n_intact=int(intact[idx].sum()),hit_intact=int(a[intact[idx]].sum()),
                        valid_time_n=int((t>=0).sum()),p50_us=float(np.median(t)/1000) if (t>=0).all() else '',
                        p95_us=float(np.percentile(t,95)/1000) if (t>=0).all() else '')
                    pairs.append(comp)
                for first, second in prefix:
                    a,b=props[first],props[second]
                    h=a['hit'][idx]
                    g=b['hit'][idx]
                    excess = h.astype(int)-g.astype(int)
                    delta2=a['selected'][idx].astype(int)-b['selected'][idx].astype(int)
                    rec = dict(**group,first=first,second=second,n=len(h),
                               first_only=int((h&~g).sum()),second_only=int((g&~h).sum()),
                               different=int((a['pred'][idx]!=b['pred'][idx]).sum()),
                               delta10=float(excess.mean()),delta2=float(delta2.mean()),
                               both_right=int((h&g).sum()),both_wrong=int((~h&~g).sum()))
                    interactions.append((rec,excess.reshape(50,20).mean(1),delta2.reshape(50,20).mean(1)))
    idx=np.flatnonzero((room==MAIN[0])&(cross==MAIN[1])&(noise==MAIN[2]))
    if 'cut' not in props:
        return dict(fold=fold)
    joint=props['joint']['hit'][idx]
    residual={key:int((joint & ~props['cut']['hit'][idx] & ~props[key]['hit'][idx]).sum())
              for key in props if key not in ('joint','cut','acute')}
    return dict(fold=fold,**residual)


def report(root,folds,arms,out):
    out.mkdir(exist_ok=True,parents=True)
    pairs,contrasts,extra=[],[],[]
    comparisons=[('joint',k) for k in arms if k!='joint']
    comparisons+=[z for z in [('stereo','mono'),('spatial','stereo'),('spatial','local'),
                              ('spatial','mono'),('local','mono')] if all(a in arms for a in z)]
    for fold in folds:
        extra.append(results(root/str(fold),arms,pairs,contrasts,comparisons))
    write(out/'conditions.csv',pairs)
    if 'cut' in arms:
        write(out/'unique.csv',extra)
    write(out/'paired.csv',[v[0] for v in contrasts])
    groups = {}
    for row,b,c in contrasts:
        key=tuple(row[k] for k in ('room','cross','noise','first','second'))
        groups.setdefault(key,[]).append((b,c))
    stats = []
    for key,rr in groups.items():
        x,z=zip(*rr)
        assert len(rr)==len(folds)
        stats.append(dict(room=key[0],cross=key[1],noise=key[2],first=key[3],second=key[4],
                          n_folds=len(folds),delta10=np.mean(x),sd10=bootstrap_sd(x),
                          delta2=np.mean(z),sd2=bootstrap_sd(z)))
    write(out/'uncertainty.csv',stats)
    for arm in arms:
        rr=[v for v in pairs if (v['room'],v['cross'],v['noise'])==MAIN and v['model']==arm]
        print(arm,[(v['correct'],v['pair_choice'],v['both10']) for v in rr],
              *(sum(v[k] for v in rr) for k in ['correct','pair_choice','both10','other','answer_changed']))
    for v in stats:
        if (v['room'],v['cross'],v['noise'])==MAIN and v['first']=='joint':
            print('joint -',v['second'],*[round(v[k]*100,3) for k in ('delta10','sd10','delta2','sd2')])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--folds',nargs='+',type=int,default=[0,1,2])
    p.add_argument('--arms',nargs='+',default=BASE)
    a=p.parse_args()
    report(a.root,a.folds,a.arms,a.output)
