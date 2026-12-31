"""Exact source-only controls for normalized-square STOP undecidability.
Variables are nonnegative integer raw symbol counts. Symbol n is the
extra loop symbol z; STOP is a separate output. No numerical approximations.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import comb,prod
import json,time

def mul(P,Q):
    R=Counter()
    for a,x in P.items():
        for b,y in Q.items():
            R[tuple(u+v for u,v in zip(a,b))]+=x*y
    return {a:x for a,x in R.items() if x}

def add(P,Q):
    R=Counter(P);R.update(Q)
    return {a:x for a,x in R.items() if x}

def power(n,i):
    return tuple(int(j==i)for j in range(n))

def linear(n,terms,c=0):
    R=Counter({(0,)*n:c})
    for i,v in terms:R[power(n,i)]+=v
    return {a:x for a,x in R.items()if x}

def equation(n,op,*ids):
    assert len(set(ids))==len(ids) and all(0<=i<n for i in ids)
    y,*x=ids
    if op=='0':assert not x;return linear(n,[(y,1)])
    if op=='1':assert not x;return linear(n,[(y,1)],-1)
    if op=='copy':assert len(x)==1;return linear(n,[(y,1),(x[0],-1)])
    if op=='+':assert len(x)==2;return linear(n,[(y,1),(x[0],-1),(x[1],-1)])
    if op=='*':
        assert len(x)==2
        return {power(n,y):1,tuple(int(j in x)for j in range(n)):-1}
    raise ValueError(op)

def val(P,N):
    return sum(c*prod(x**d for x,d in zip(N,a))for a,c in P.items())

def powers_to_binomial(P,n):
    # x^d = sum_{k=0}^d k! S(d,k) binom(x,k)
    def coeff(d,k):
        return sum((-1)**(k-i)*comb(k,i)*i**d for i in range(k+1))
    Q=Counter()
    for a,c in P.items():
        for b in product(*(range(d+1)for d in a)):
            Q[b]+=c*prod(coeff(d,k)for d,k in zip(a,b))
    return {a:c for a,c in Q.items()if c}

def multiset_words(counts):
    if not any(counts):yield ();return
    for i,n in enumerate(counts):
        if n:
            R=list(counts);R[i]-=1
            for w in multiset_words(tuple(R)):yield (i,)+w

def encode(n,eqs):
    # Circuit fanout premise checked, including copies and final equality.
    assert sum(e[0]=='1' for e in eqs)<=1
    uses=Counter(i for e in eqs for i in e[1:])
    assert uses and max(uses.values())<=3
    E=[equation(n,*e)for e in eqs];P={}
    for e in E:P=add(P,mul(e,e))
    Q=powers_to_binomial(P,n)
    assert all(sum(b)<=4 and abs(c)<=12 for b,c in Q.items())
    W={}
    for b,c in Q.items():
        for w in multiset_words(b+(1,)):
            assert w not in W
            W[w]=c
    assert all(len(w)<=5 and abs(c)<=12 for w,c in W.items())
    return E,P,Q,W

def subseq(x,w):
    d=[1]+[0]*len(w)
    for t in x:
        for i in range(len(w)-1,-1,-1):
            if w[i]==t:d[i+1]+=d[i]
    return d[-1]

def scores(x,n,W):
    t=x.count(n)
    s=sum(c*subseq(x,w) for w,c in W.items())
    Z=1+t*t+s*s;b=F(1,n+2)
    # raw loop and STOP; other raw symbols have zero amplitude
    return (b+t*t)/Z,(b+s*s)/Z,t,s

def control():
    start=time.perf_counter()
    # First circuit unsatisfiable: c=1, d=c+x, d=0.
    A=(3,(('1',0),('+',2,0,1),('0',2)))
    # Second circuit includes a nonzero degree-four square, but has no solution.
    B=(5,(('1',0),('copy',1,0),('*',3,1,2),('+',4,0,2),('copy',3,4)))
    # Third forces a shared variable to its maximum allowed three equations.
    C=(6,(('1',0),('copy',1,0),('copy',2,0),('*',4,1,3),('+',5,2,3)))
    tests=checks=nonzero=0;res=[]
    for n,eq in (A,B,C):
        E,P,Q,W=encode(n,eq);mroot=0
        for N in product(range(3),repeat=n):
            p=val(P,N)
            assert p==sum(val(e,N)**2 for e in E)
            assert p==sum(c*prod(comb(x,k)for x,k in zip(N,a))for a,c in Q.items())
            mroot+=p==0;checks+=2
            # Deliberately interleave loop symbol before, among, after variables.
            v=tuple(j for j,k in enumerate(N)for _ in range(k))
            for t in (0,1,3):
                x=(n,)*(t//2)+v[::2]+(n,)*(t%2)+v[1::2]+(n,)*(t//2)
                z,s,tt,ss=scores(x,n,W)
                assert tt==t and ss==t*p
                assert z+s+n*F(1,n+2)/(1+t*t+ss*ss)==1
                if p>0:assert s>=min(F(1,n+2),F(1,3));nonzero+=1
                if p==0 and t>=3:
                    # From t>=3, infinite-loop probability >= 1 - (1-b)/(t-1).
                    assert z==1-F(1-F(1,n+2),1+t*t)
                    assert 1-(1-F(1,n+2))/F(t-1)>0
                tests+=1;checks+=4
        res.append(dict(variables=n,equations=len(eq),terms=len(W),
                        max_abs=max(map(abs,W.values())),max_rank=max(map(len,W)),
                        roots_in_small_cube=mroot))
    assert res[0]['roots_in_small_cube']==0
    # B example as written requires 1*x=1+x, so also has no solution.
    # C contains explicit root (1,1,1,1,1,2).
    assert res[2]['roots_in_small_cube']>0
    return dict(cases=res,exact_checks=checks,raw_prefix_law_checks=tests,
                nonzero_floor_checks=nonzero,seconds=time.perf_counter()-start,
                scope='constructed finite checks; undecidability established by reduction, not enumeration')
if __name__=='__main__':print(json.dumps(control()))
