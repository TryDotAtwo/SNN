from renew_poly import *
from renew_bank import Bank,power_score,cmp,coordinate,best_single
from random import Random
from fractions import Fraction as F
import json
def generic():
    R=Random(910);G=[F(i,12)for i in range(13)];old=F(1,2);stats=Counter()
    for rep in range(80):
        H=[]
        for j in range(1+R.randrange(4)):
            n=R.randrange(1,7);E=[]
            for u in range(n):
                for v in range(u+1,n+1):
                    if u+1==v or R.randrange(3)==0:
                        E.append((u,v,tuple(F(R.randrange(1,6),7)for k in range(1+R.randrange(3)))))
            H.append(Family(n,E,G,force='direct' if j%2 else None))
        # Include duplicate exact family to test global factor grouping.
        H.append(H[0]);B=Bank(H,old);assert B.log['documents']==len(H)
        b=[R.randrange(-8,9)for _ in G];z=prod(f.exact(old)for f in H);out=[]
        for x,k in zip(G,b):
            a=prod(f.exact(x)for f in H)/z*F(2)**(-k)
            assert a==B.fraction(x,k)
            assert cmp(B.score(x,k),power_score(((a,1),),0))==0
            out.append(a);stats['prices']+=1
        w=max(range(len(out)),key=lambda i:(out[i],-i))
        for bounded in (False,True):
            i,s,L=B.best(G,b,R.randrange(len(G)),bounded)
            assert i==w and cmp(s,power_score(((out[w],1),),0))==0
            stats['exact_choice']+=1;stats['pruned']+=L['pruned_points']
    # Exact zero at candidate can be legitimate, no logarithm of zero.
    H=[Family(1,[(0,1,affine(0,1))],G)];B=Bank(H,old)
    assert B.score(0) is None and B.best([F(0),F(1)],[-100,0])[0]==1
    return dict(stats)
def actual(wire,root):
    from renew_abi import Trace,Corpus
    from renew_actual import DOC,SHA
    import hashlib
    assert hashlib.sha256(wire).hexdigest()==SHA
    t=Trace(DOC,wire,root);C=Corpus([t,t]) # two independent reset copies; law multiplicity
    row=next(iter(t.sdep));edits=[('gate',2),('shape',row,0),('base',None,0)]
    out=[]
    for e in edits:
        v=sorted({1,9,127,255,t.incumbent(e)}) # predeclared minimal physical comparison
        if e[0]=='shape':v=sorted(set(v)|{0})
        a,_=C.vector(e,v,priced=True);j=max(range(len(v)),key=lambda i:(a[i],-i))
        y,s,L=coordinate(C,e,v);assert y==v[j] and cmp(s,power_score(((a[j],1),),0))==0
        out.append(dict(grid=len(v),edit=e[0],ledger=L))
    return out
