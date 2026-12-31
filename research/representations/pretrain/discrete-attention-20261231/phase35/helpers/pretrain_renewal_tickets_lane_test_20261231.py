from fractions import Fraction as F
from random import Random
from itertools import product
from math import prod,lcm
from renewal_lanes import *
from pretrain_critic_rounded_forward_20261231 import project

def ref(A,D,rule):
    K=len(A);S=sum(A);M=D-K+1
    A=tuple(x/S for x in A)
    m=[ceil_pos(M*x.numerator,x.denominator) for x in A]
    for _ in range(D-sum(m)):
        j=min(range(K),key=lambda i:(F(m[i])/A[i],i) if rule=='maximin' else (F(m[i],D)-A[i],i));m[j]+=1
    return tuple(m)
def test():
    rng=Random(20261231);counts=Counter();lanes=Counter();denoms=0
    for v in range(400):
        K=rng.randint(1,12);D=K+rng.randint(0,32);R=[]
        for i in range(K):
            z={}
            for _ in range(rng.randint(1,6)):add(z,rng.randint(1,500),rng.randint(1,500))
            R.append(z)
        V=[frac(z) for z in R];L=sum(V).numerator
        for width in (16,64,128):
            A=Arithmetic(width,'lanes' if v%3==0 else 'auto')
            for rule in ('maximin','additive'):
                m=A.project(R,D,L,rule);assert m==ref(V,D,rule)
                assert min(F(z,D)/(a/sum(V)) for z,a in zip(m,V))>=F(D-K+1,D)
                if rule=='maximin':
                    J,T=ints(R);assert m==project(J,D)[0]
                counts['projections']+=1
            m,lam=A.robust_project(R,D)
            assert min(F(z,D)/(a/sum(V)) for z,a in zip(m,V))>=lam and min(m)>0 and sum(m)==D
            counts['robust']+=1
            out=A.winner(dict(enumerate(R)),L);assert out==max(range(K),key=lambda i:V[i]);counts['rankings']+=1
            for _ in range(3):
                i,j=rng.randrange(K),rng.randrange(K);a,b=rng.randrange(8),rng.randrange(8)
                u=V[i]*a-V[j]*b
                assert A.sign(R[i],R[j],a,b)==(u>0)-(u<0);counts['comparisons']+=1
            lanes.update(A.stat)
    # Very large cross-denominator support, avoid global clearing (exact
    # rational brute only verification). 16 actual large coprime-ish values.
    R=[{(1<<i)+1:((1<<i)+1)//(3+j)} for j,i in enumerate(range(211,243,2))]
    V=list(map(frac,R));L=sum(V).numerator;A=Arithmetic(64,'lanes')
    m=A.project(R,256,16,'maximin');w=A.winner(dict(enumerate(R)),16)
    # m seed/leftovers may need fallback if values near exact thresholds.
    assert m==ref(V,256,'maximin') and w==0
    large=dict(A.stat);large['global_den_bits']=lcm(*(next(iter(r))for r in R)).bit_length()
    # Deliberate near-tie: fixed width cannot certify, exact fallback.
    A=Arithmetic(32,'lanes');d=(1<<120)+1
    x={d:1,d+2:d};y={d+2:d+1}
    assert A.sign(x,y)==1 and A.stat['exact_comparison_fallback']==1
    # exact equality across different denominators, not a numerical tie.
    assert A.sign({5:1,10:1},{10:3})==0
    hard=Arithmetic(32,'lanes',exact_bits_cap=64)
    try:hard.sign(x,y);assert False
    except Unresolved:pass
    m,lam=hard.robust_project((x,y),256)
    v=list(map(frac,(x,y)));assert min(F(z,256)/(a/sum(v)) for z,a in zip(m,v))>=lam
    try:hard.score(total((x,y)),4);assert False
    except Unresolved:pass
    # The cap is a declared arithmetic payload bound, not full RSS.
    assert hard.score(total((x,y)),4,'interval')[0]>0
    tiny=({d:1},{d+2:1})
    try:hard.project(tiny,3,1);assert False
    except Unresolved:pass
    m,lam=hard.robust_project(tiny,3);v=list(map(frac,tiny))
    assert min(F(z,3)/(a/sum(v)) for z,a in zip(m,v))>=lam
    return dict(counts=dict(counts),work=lanes,large=large,near_tie=A.stat,status='PASS')
if __name__=='__main__':
    import json
    print(json.dumps(test()))
