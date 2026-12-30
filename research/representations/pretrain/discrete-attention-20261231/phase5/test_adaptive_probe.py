"""Independent miniature exhaustive objective check. Finite mechanics, not trained performance."""
from fractions import Fraction as F
from itertools import product
from math import log
from collections import Counter
from adaptive_probe import train_tree,Row,Bank,encode
def all_programs(samples,depth):
    # samples = [(example, list of visible distinct names)]
    n=len(samples[0][1]);yield None
    for i in range(n):yield ('s',i,1)
    if not depth:return
    for i,j in product(range(n),repeat=2):
        children={}
        for x,v in samples:
            val=x['map'].get((v[i],v[j]));w=list(v)
            if val is None:o=0
            elif val in v:o=1+v.index(val)
            else:o=1+len(v);w.append(val)
            children.setdefault(o,[]).append((x,w))
        ks=list(children)
        for policies in product(*(all_programs(children[k],depth-1) for k in ks)):
            yield ('p',i,j,dict(zip(ks,policies)))
def real(p,x,v):
    v=list(v);m=len(v)
    while p is not None and p[0]=='p':
        _,i,j,c=p;y=x['map'].get((v[i],v[j]))
        if y is None:o=0
        elif y in v:o=v.index(y)+1
        else:o=len(v)+1;v.append(y)
        p=c.get(o)
    if p is None:return F(1)
    val=v[p[1]];ok=True;z=F(1)
    for i,b in enumerate(x['raw']):
        if ok and i<len(val):
            z*=F(257,2) if val[i]==b else F(1,2)
            if val[i]!=b:ok=False
    return z
def bytes_cost(p,n):
    if p is None:return 0
    if p[0]=='s':return 3 # test values/gate all fit one uvar
    return 3+(n+2+7)//8+sum(bytes_cost(child,n+int(o==n+1)) for o,child in p[3].items())
def check():
    example_chain=('p',0,0,{2:('p',1,1,{3:('s',2,1)})})
    length=1+int(8*bytes_cost(example_chain,1)/(log(257/2)/log(2)))
    a,b,c=(bytes([i])*length for i in (1,2,3));cases=[]
    for u,v in product(range(3),repeat=2):
        x={'raw':(a,b,c)[u],'map':{(a,a):b,(b,b):c}}
        y={'raw':(c,a,b)[v],'map':{(c,c):a,(a,a):b}}
        cases.append([(x,[a]),(y,[c])])
    cases+= [[({'raw':c,'map':{(a,a):b,(b,b):c}},[a])],[({'raw':a,'map':{}},[a]),({'raw':b,'map':{(a,a):b}},[a])]]
    comparisons=progs=0;true_chain=False
    for ss in cases:
        rr=[]
        for x,v in ss:
            q=Bank()
            for (a,b),c in x['map'].items():q.put(0,a,b,c)
            rr.append((Row(0,tuple(v),x['raw'],[1/256]*len(x['raw']),2,q),tuple(v)))
        for depth in range(3):
            best=F(0)
            for p in all_programs(ss,depth):
                r=F(1,2**(8*bytes_cost(p,1)))
                for x,v in ss:r*=real(p,x,v)
                best=max(best,r);progs+=1
            net,raw,sz,policy,reads=train_tree(rr,1,depth,2,None,Counter())
            assert len(encode(policy,1))==sz and abs(log(best)-net)<1e-10
            if len(ss)==1 and depth==2 and policy and policy[0]=='p':
                ctr=policy[3].get(2);true_chain=bool(ctr and ctr[0]=='p' and max(ctr[1:3])>=1)
            comparisons+=1
    assert true_chain # positive capacity control, not observed in previous natural/factor fits
    return dict(exact_global_compares=comparisons,fully_enumerated_policies=progs,synthetic_capacity_true_chained_address=true_chain)
