"""Maximin ticket projection and proper low-bit causal forward law.
No learned data or provider internals. Exact integers/rationals, small reference.
"""
from fractions import Fraction as F
from itertools import product
from math import prod
from random import Random

def project(A,D):
    # Nonnegative integer unnormalised weights, D >= number positive.
    A=tuple(A); S=sum(A); J=[j for j,a in enumerate(A) if a]
    assert all(isinstance(a,int) and a>=0 for a in A) and S>0 and D>=len(J)
    M=D-len(J)+1
    m=[(M*a+S-1)//S for a in A]
    assert sum(m)<=D
    while sum(m)<D:
        # min m_j/A_j, exact; lowest index tie
        j=J[0]
        for k in J[1:]:
            if m[k]*A[j]<m[j]*A[k]:j=k
        m[j]+=1
    lam=min(F(m[j]*S,D*A[j]) for j in J)
    assert F(M,D)<=lam<=1 and sum(m)==D
    return tuple(m),lam

def ints(v):
    from math import lcm
    v=tuple(map(F,v));L=lcm(*(x.denominator for x in v))
    return tuple(x.numerator*(L//x.denominator) for x in v)

def evolve(v,M):
    return tuple(sum(a*b for a,b in zip(v,col)) for col in zip(*M))

def laws(tick, kernels):
    D=sum(tick);assert D>0
    nxt=[evolve(tick,M) for M in kernels]
    mass=[F(sum(v),D) for v in nxt]
    assert all(x>=0 for x in mass) and sum(mass)==1
    return tuple(mass),nxt

def observe(tick,kernels,y):
    P,v=laws(tick,kernels)
    assert P[y]>0
    m,lam=project(ints(v[y]),sum(tick))
    return P[y],m,lam

def compositions(n,k):
    if k==1:yield (n,);return
    for a in range(n+1):
        for r in compositions(n-a,k-1):yield (a,)+r

def selftest():
    rng=Random(20261231);brute=paths=steps=0
    for _ in range(400):
        k=rng.randint(1,6);A=tuple(rng.randrange(0,20) for _ in range(k))
        if not sum(A):A=(1,)+A[1:]
        D=rng.randint(sum(a>0 for a in A),sum(a>0 for a in A)+6)
        v,lam=project(A,D);S=sum(A)
        best=F(0)
        for m in compositions(D,k):
            b=min(F(z*S,D*a) for z,a in zip(m,A) if a)
            best=max(best,b);brute+=1
        assert best==lam
    for _ in range(72):
        k=rng.randint(1,5);D=k+rng.randrange(6)
        prior=tuple([1]*(k-1)+[D-k+1])
        # Finite stochastic raw-labelled transition kernels, may have zeros.
        R=[]
        for i in range(k):
            r=[rng.randrange(6) for j in range(2*k)]
            if not sum(r):r[0]=1
            R.append([F(x,sum(r)) for x in r])
        K=[tuple(tuple(r[a*k:(a+1)*k]) for r in R) for a in range(2)]
        for s in product(range(2),repeat=5):
            v=tuple(F(x,D) for x in prior);m=prior;L=lam=F(1)
            for y in s:
                v=evolve(v,K[y])
                if not sum(v):break
                # Exact cumulative predictive lower bound, omit last projection.
                prob,m1,l=observe(m,K,y)
                L*=prob
                assert L>=lam*sum(v)
                lam*=l;m=m1
                assert all(L*F(z,D)>=lam*a for z,a in zip(m,v))
                steps+=1
            paths+=1
    # Sharp uniform *one-step coordinate* factor, approaching point mass.
    for k in range(2,8):
        D=256;A=[10**12]+[1]*(k-1)
        m,lam=project(A,D)
        assert m[0]==D-k+1 and m[1:]==(1,)*(k-1)
        assert F(D-k+1,D)<=lam<F(D-k+1,D)+F(1,10**9)
    return dict(brute_ticket_vectors=brute,raw_paths=paths,forward_steps=steps,sharp_controls=6,status="PASS")
if __name__=="__main__":
    import json
    print(json.dumps(selftest()))
