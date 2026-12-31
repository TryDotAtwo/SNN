from renew_poly import *
from renew_bank import Bank,power_score,cmp
from renew_opt import logconcave,choose_logconcave
from random import Random
from fractions import Fraction as F
def run():
    assert logconcave(canon((0,0,1)),255)
    assert not logconcave(canon((1,0,1)),255)
    assert logconcave(canon((0,1,0)),255)
    # Product of affine factors, arbitrary nonuniform rational x-grid,
    # signed price groups, zero endpoints, exact tie plateaus.
    R=Random(12);G=sorted({F(0),F(1)}|{F(R.randrange(1,255),256)for _ in range(70)})
    n=0;used=0
    for rep in range(80):
        rows=[]
        for i in range(1+R.randrange(9)):
            u,v=R.randrange(0,8),R.randrange(0,8)
            if not (u or v):u=1
            rows.append(Family(1,[(0,1,affine(u,v))],G))
        B=Bank(rows,F(1,2));bits=[0]*(len(G)//2)+[R.randrange(-4,5)]*(len(G)-len(G)//2)
        X=[B.fraction(x,z)for x,z in zip(G,bits)]
        w=max(range(len(X)),key=lambda i:(X[i],-i))
        i,s,L=B.best(G,bits,R.randrange(len(G)))
        assert i==w and cmp(s,power_score(((X[i],1),),0))==0
        used+=L.get('certified_concavity',0);n+=1
    assert used==n
    return dict(choices=n,certified_concavity=used)
