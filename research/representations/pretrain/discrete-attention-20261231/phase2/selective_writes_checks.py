
import random,math
from raw_selective_writes import *
from raw_synthesis import segments
r=random.Random(983117); checks=0;peak=0;examples=0;adds=0;removes=0;maxerr=0.
for t in range(80):
    ng=r.randrange(1,4);f=[b'A',b'B',b'C',b'r',b's',b'X'];docs=[b' '.join(r.choices(f,k=r.randrange(9,45))) for i in range(ng)]
    bg=[[.05+.75*r.random() for x in d] for d in docs] # realized probabilities; a normalized remaining alphabet exists.
    H=3;A=common_anchors(docs,(32,)) if t%2 else [];D=4
    fields=[('h',j) for j in range(3)]+[('t',0)]
    def gen(n):
        if n==0:return r.choice(fields)
        s=r.randrange(n);return ('g',gen(s),gen(n-1-s))
    R=gen(1+r.randrange(3));W=[tuple(r.choice(fields) for i in range(3)) for _ in range(2)]
    cfg={'read':R,'writes':W,'delimiters':[32]}
    base,_,dg=all_flips(docs,bg,cfg=cfg,slots=H,denominator=D,anchors=A)
    classes=sorted(dg['observed_categories'])
    off={c for c in classes if r.random()<.2}
    w=[r.choice([.5,1.,2.]) for d in docs]
    base,table,dg=all_flips(docs,bg,cfg=cfg,slots=H,denominator=D,anchors=A,suppressed=off,doc_weights=w)
    for c in [None,*classes]:
        expected=base if c is None else table.get(c,base)
        if c is not None:
            if c in off:adds+=1
            else:removes+=1
        off2=off if c is None else off^{c}
        for j in range(1,D):
            ref=sum(m*math.fsum(a-math.log(p) for a,p in zip(replay(doc,bg0,cfg=cfg,slots=H,denominator=D,anchors=A,suppressed=off2,ticket=j),bg0)) for doc,bg0,m in zip(docs,bg,w))
            e=abs(ref-expected[j-1]);maxerr=max(maxerr,e);checks+=1
            if e>1e-8:raise Exception(t,c,j,ref,expected,e)
    examples+=bool(table);peak=max(peak,dg['peak_pending_class_pairs'])
print(dict(cases=80,checks=checks,maxerr=maxerr,adds=adds,deletes=removes,nonempty=examples,peak_pending=peak))
