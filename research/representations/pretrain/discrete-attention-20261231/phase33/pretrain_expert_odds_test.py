"""Exact finite controls for per-state odds, no raw corpus."""
from fractions import Fraction as F
from itertools import product
from collections import Counter
from random import Random
from math import prod
from expert_dyadic import *
from expert_runs import Runs,paired_block,range_key,exact_key,rising,prior
from expert_odds import State,Routed,try_argmax,ratio_box,fit_compare
import json

def rational(R):
    return F(R.randrange(1,100),R.randrange(1,100))*F(2)**R.randrange(-40,41)
def arithmetic_controls():
    R=Random(612);L=Counter()
    for _ in range(250):
        p=R.randrange(2,65);A=Arithmetic(p);x=rational(R);y=rational(R);a=A.exact(x);b=A.exact(y)
        assert a.contains(x)and b.contains(y)
        for z,v in ((A.add(a,b),x+y),(A.mul(a,b),x*y),(A.div(a,b),x/y),(A.power(a,5),x**5)):
            assert z.contains(v)and z.lo.m.bit_length()<=p and z.hi.m.bit_length()<=p
            L['directed_arithmetic_cells']+=1
        # Endpoint order independent of representational precision.
        assert D(2,3)==D(1,4)and D(2,3)<D(17,0)
    A=Arithmetic(8);z=Box(D(128,10**9),D(128,10**9));x=Box(D(128,-10**9),D(128,-10**9))
    a=A.add(z,x);assert a.lo==z.lo and a.hi>z.hi and a.hi.m.bit_length()==8
    b=A.div(z,x);assert b.point()and b.lo==D(1,2*10**9)
    L['huge_exponent_no_dense_shift']=1
    for _ in range(200):
        a=F(R.randrange(1,100),R.randrange(1,10));b=F(R.randrange(1,100),R.randrange(1,10));n=R.randrange(0,77)
        v=prod((a+i)/(b+i)for i in range(n));p=R.randrange(3,23)
        z=paired_block(a,b,n,Arithmetic(p));w=paired_block(a,b,n,Arithmetic(p),F(2)**-p)
        assert z.contains(v)and w.contains(v)
        L['rising_ratio_block_cells']+=2
    return dict(L)
def norm(R,J):
    v=[R.randrange(0,9)for _ in range(J)]
    if not any(v):v[R.randrange(J)]=1
    return tuple(F(x,sum(v))for x in v)
def direct_vector(B,E,c,C):
    n=sum(c);N=sum(C)
    return tuple(tuple((a*p+x+b*y)/(a+n+b*N)for p,x,y in zip(B,c,C))for a,b in E)
def direct_fit(W,a,b,bits):
    return prod(sum(x*y for x,y in zip(a,v))/sum(x*y for x,y in zip(b,v))for v in W)>F(2)**bits
def stream_controls():
    R=Random(729);L=Counter()
    for rep in range(60):
        K=R.randrange(2,5);Q=R.randrange(1,4);J=R.randrange(2,6)
        B={q:tuple(F(x,sum(v))for x in v)for q in range(Q)for v in [[R.randrange(1,8)for _ in range(K)]]}
        E=tuple((F(2)**R.randrange(-2,4),F(0)if rep%3==0 or R.randrange(2)==0 else F(2)**R.randrange(-2,4))for _ in range(J))
        p=R.randrange(3,10);T=Routed(B,E,p)
        C=[0]*K;c={q:[0]*K for q in B};W={q:[F(1)]*J for q in B}
        for t in range(R.randrange(4,25)):
            q=R.randrange(Q);y=R.randrange(K);s=T.state(q);pi=norm(R,J)
            V=direct_vector(B[q],E,c[q],C);u=[sum(w*a*v[j]for w,a,v in zip(W[q],pi,V))for j in range(K)]
            ans,method=T.greedy(q,pi);assert ans==max(range(K),key=lambda j:(u[j],-j))
            L['causal_greedy_exact']+=1;L['greedy_'+method]+=1
            T.observe(q,y)
            for j,v in enumerate(V):W[q][j]*=v[y]
            c[q][y]+=1;C[y]+=1
            ratios=tuple(v/W[q][s.ref]for v in W[q])
            assert s.exact_odds()==ratios
            assert all(b.contains(x)for b,x in zip(s.boxes,ratios))
            # Every run pairing and signed overlapping key denotes exact odds.
            for j,e in enumerate(E):
                assert prod(rising(a,n)/rising(b,n)for a,b,n in s.runs.pairs(e,E[s.ref]))==ratios[j]
                L['exact_run_and_interval_odds']+=1
            if all(not b for a,b in E):assert not s.runs.den and not any(s.runs.num)
        for _ in range(4):
            a,b=norm(R,J),norm(R,J);k=R.randrange(-2,3)
            S=list(T.S.values());QW=[W[q]for q in T.S]
            z,m=fit_compare(S,b,a,k,p)
            assert z==direct_fit(QW,a,b,k)
            L['strict_priced_fit']+=1;L['fit_'+m['method']]+=1
    return dict(L)
def ratio_controls():
    R=Random(838);L=Counter()
    for _ in range(100):
        J=R.randrange(2,8);p=R.randrange(4,15);A=Arithmetic(p)
        B=[]
        for j in range(J):
            a,b=sorted((rational(R),rational(R)))
            B.append(Box(A.exact(a).lo,A.exact(b).hi))
        a,b=norm(R,J),norm(R,J)
        box,m,z=ratio_box(B,a,b,A)
        V=[]
        for v in product(*[(x.lo.value(),x.hi.value())for x in B]):
            V.append(sum(x*y for x,y in zip(a,v))/sum(x*y for x,y in zip(b,v)))
        assert box.contains(min(V))and box.contains(max(V))
        if z is not None:assert min(V)==max(V)==z
        L['fractional_box_vertex_controls']+=len(V)
    return dict(L)
def proofs_controls():
    B={0:(F(1,2),F(1,2)),1:(F(1,2),F(1,2))}
    E=((F(1),F(0)),(F(1),F(1)))
    T=Routed(B,E,5);U=Routed(B,E,5)
    for q,y in ((0,0),(1,0),(0,0),(1,1)):T.observe(q,y)
    for q,y in ((0,0),(1,1),(0,0),(1,0)):U.observe(q,y)
    assert T.C==U.C and all(T.S[q].runs.c==U.S[q].runs.c for q in B)
    assert T.S[0].exact_odds()==(1,F(7,6)) and U.S[0].exact_odds()==(1,F(5,6))
    for _ in range(5):T.observe(1,1);U.observe(1,1)
    pi=(F(1,9),F(8,9))
    assert T.C==U.C and T.S[0].vectors(T.N,T.C)==U.S[0].vectors(U.N,U.C)
    assert T.greedy(0,pi)[0]==1 and U.greedy(0,pi)[0]==0
    # New library without replay, provided full source run history retained.
    V=((F(1),F(0)),(F(3,2),F(1,2)),(F(1,4),F(4)))
    W=T.S[0].rebind(V,p=5);R=Routed(B,V,5)
    for q,y in ((0,0),(1,0),(0,0),(1,1)):R.observe(q,y)
    for _ in range(5):R.observe(1,1)
    assert W.exact_odds()==R.S[0].exact_odds()
    assert all(x.contains(v)for x,v in zip(W.boxes,R.S[0].exact_odds()))
    # Projective reset exactly at return to prior for fixed union menu.
    # alpha/(1+beta)=1 for both experts when all observed words use q0.
    E=((F(1),F(0)),(F(2),F(1)))
    T=Routed(B,E,8);U=Routed(B,E,8)
    for k in range(1024):
        y=(k%3==0);T.observe(0,y);U.observe(0,y)
    before=T.S[0].footprint();assert before['denominator_runs']==1 and before['numerator_runs']==2
    assert T.S[0].try_reset()and T.S[0].runs.n==1024
    after=T.S[0].footprint();assert not after['retained_odds_observations']and not after['denominator_runs']
    try:T.S[0].rebind(((F(3),F(0)),))
    except AssertionError:pass
    else:assert False,"new menu must not reuse dropped history"
    for q,y in ((1,1),(1,0),(0,0),(1,1),(0,1),(0,0)):
        T.observe(q,y);U.observe(q,y)
        assert T.S[q].exact_odds()==U.S[q].exact_odds()
        assert T.greedy(q,(F(2,3),F(1,3)))[0]==U.greedy(q,(F(2,3),F(1,3)))[0]
    # A true tie between learned fixed menu experts with different products.
    E=((F(1),F(0)),(F(1),F(4)));T=Routed(B,E,3)
    T.observe(0,0);T.observe(0,0)
    for _ in range(5):T.observe(1,1)
    s=T.S[0];w=s.exact_odds();v=s.vectors(T.N,T.C)
    d=[w[j]*(v[j][0]-v[j][1])for j in range(2)];assert d[0]>0>d[1]
    p=-d[1]/(d[0]-d[1]);q=(p,1-p)
    assert sum(a*b for a,b in zip(q,d))==0
    y,m=T.greedy(0,q);assert y==0
    # A strict price tie: model score ratio equals 2 exactly.
    E=((F(16),F(0)),(F(1,4),F(0)));T=Routed(B,E,3)
    for _ in range(20):T.observe(0,0)
    s=T.S[0];w=s.exact_odds();r=w[1]/w[0];assert r>2
    p=1/(r-1);old=(F(1),F(0));new=(1-p,p);assert s.exact_ratio(new,old)==2
    z,f=fit_compare([s],old,new,1,3);assert z is False
    # Huge code length threshold represented only as explicit exponent.
    z,k=fit_compare([s],old,new,10**8,3);assert z is False
    return {'same_final_counts_distinct_odds':['7/6','5/6'],
            'same_counts_distinct_greedy':True,'new_union_from_retained_runs':True,'new_union_after_reset_refused':True,
            'exact_projective_reset_before':before,'exact_projective_reset_after':after,
            'exact_greedy_tie_method':m,'strict_priced_tie_method':f['method'],
            'huge_price_comparison_without_expansion':True}
def run():return {'arithmetic':arithmetic_controls(),'stream':stream_controls(),'ratio':ratio_controls(),'proofs':proofs_controls()}
if __name__=='__main__':print(json.dumps(run(),sort_keys=True))
