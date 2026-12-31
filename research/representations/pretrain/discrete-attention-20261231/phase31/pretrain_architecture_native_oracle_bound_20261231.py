"""Exact oracle upper bound for candidate native source families with exogenous raw observable archive.
Old rows are normalized observed-posterior path transitions, NOT raw model next-token probabilities.
New allowed rows are relative-likelihood point arcs for deterministic old captures.
"""
from fractions import Fraction as F
from itertools import product
from collections import Counter
import json
def upper(old,allowed):
    n=len(old);assert len(allowed)==n
    V=[F(0)]*(n+1);V[n]=1;policy=[None]*n;row_product=F(1)
    for t in range(n-1,-1,-1):
        assert all(t<j<=n and p>=0 for j,p in old[t])and sum(p for j,p in old[t])==1
        a=sum((p*V[j]for j,p in old[t]),F(0));which=None;m=F(1)
        for j,p in allowed[t]:
            assert t<j<=n and p>=0
            m=max(m,p);b=p*V[j]
            if b>a:a=b;which=(j,p)
        V[t]=a;policy[t]=which;row_product*=m
    return V[0],policy,row_product
def actual(old,choices):
    n=len(old);V=[F(0)]*(n+1);V[0]=1
    for t in range(n):
        row=old[t]if choices[t] is None else (choices[t],)
        for j,p in row:V[j]+=V[t]*p
    return V[-1]
def bound_prune(docs,wire_bytes,incumbent_ratio=F(1),incumbent_wire_bytes=0):
    # Compare exact full raw evidence times literal binary checkpoint prior; no ln rounding.
    z=F(1);candidates=[]
    for old,support in docs:
        x,_,y=upper(old,support);z*=x;candidates.append(x)
    lhs=z*F(2)**(-8*wire_bytes);rhs=max(F(1),incumbent_ratio*F(2)**(-8*incumbent_wire_bytes))
    return lhs<=rhs,z,candidates
def check():
    # Mutually exclusive branches show why multiplying local maxima can overstate by an arbitrary factor.
    old=[[(1,F(1,2)),(2,F(1,2))],[(3,F(1))],[(3,F(1))]]
    A=[[],[(3,F(7))],[(3,F(7))]];v,p,w=upper(old,A);assert v==7 and w==49
    import random
    rg=random.Random(1);checks=0
    for n in range(1,8):
        for rep in range(15):
            old=[];a=[]
            for i in range(n):
                J=list(range(i+1,n+1));w=[rg.randrange(1,7)for j in J];old.append([(j,F(k,sum(w)))for j,k in zip(J,w)])
                J=rg.sample(J,min(len(J),2));a.append([(j,F(rg.randrange(0,13),3))for j in J])
            v,p,w=upper(old,a);x=max(actual(old,s)for s in product(*[[None]+A for A in a]));assert x==v==actual(old,p)and v<=w
            checks+=1
    prune,z,r=bound_prune([(old,a)],1)
    # Independent observed sequence reset: product of per-doc relaxed maxima.
    return dict(exact_bruteforce_policy_controls=checks,branch_example_oracle='7',product_row_sum='49',scope='exact training upper not deployed oracle; no corpus or quality claims')
if __name__=='__main__':print(json.dumps(check(),sort_keys=True))
