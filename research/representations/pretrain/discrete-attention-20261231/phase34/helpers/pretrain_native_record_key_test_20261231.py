"""Minimal exact controls for new temporal-key compiler + dyadic arithmetic."""
from fractions import Fraction as F
from random import Random
from itertools import product
import json,math
import pretrain_native_record_key_basis_20261231 as K
import pretrain_native_record_key_exact_20261231 as X
r=Random(13);arith=0
def exact(a):
    q,e=a;return F(q)*(F(2)**e)
for p in (3,8,17,53):
    A=X.Arithmetic(p)
    for i in range(250):
        x=F(r.randrange(100000),r.randrange(1,100000))*(F(2)**r.randrange(-200,201))
        y=F(r.randrange(1,100000),r.randrange(1,100000))*(F(2)**r.randrange(-200,201))
        a=A.point(x);b=A.point(y)
        for q,v in [(a,x),(b,y),(A.add(a,b),x+y),(A.mul(a,b),x*y),(A.div(a,b),x/y),(A.add(A.one,a),1+x)]:
            assert exact(q[0])<=v<=exact(q[1])
            assert not q[0][0] or q[0][0].bit_length()==p
            assert not q[1][0] or q[1][0].bit_length()==p
            if v:assert exact(q[1])/exact(q[0])<F(1)+F(16,2**p)
            arith+=1

cases=100;subsets=0;partial=0;closure=0;gate=0;certs=0
for _ in range(cases):
    k=r.randrange(7);n=r.randrange(1,14)
    D=[(r.randrange(1<<k),bytes([65+r.randrange(5)])) for j in range(n)]
    L=K.latest_frontier(tuple(reversed(D)));Z=K.max_zeta(D,k)
    full=(1<<n)-1;features=tuple((j,0) for j in range(k))
    masks={f:sum(1<<j for j,(d,v) in enumerate(D) if not(d>>f[0]&1)) for f in features}
    Q=K.Q(0,0,0,b'',True,tuple(v for d,v in D),0,(n+7)//8)
    T=K.Tape(features,masks,full,(Q,),Q.width,n,0,1,(2,1))
    best={}
    for S in range(1<<k):
        key=tuple(f for j,f in enumerate(features) if S>>j&1)
        E=full
        for f in key:E&=masks[f]
        if E:best[E]=min(best.get(E,999),K.keywire_len(key))
        a=K.readout_one(D,S);b=K.readout_one(D,S,True)
        assert a==K.latest_one(L,S)==Z[S]==T.predict(E,0)[0]
        assert b==T.predict(E,1)[0];subsets+=1
    C=K.closure(T);assert C['complete'] and set(C['variants'])==set(best)
    assert all(min(K.keywire_len(q) for q in v)==best[E] for E,v in C['variants'].items());closure+=1
    for z in range(5):
        S=r.randrange(1<<k);E=r.randrange(1<<k)&~S;P=K.options_for_partial(tuple(reversed(D)),S,E,k)
        for mask in range(1<<k):
            if mask&S==S and not(mask&E):assert K.readout_one(D,mask) in P
        partial+=1
    a=tuple(F(r.randrange(1,50),50) for j in range(r.randrange(1,7)));H=(1<<len(a))-1;miss=r.randrange(10)
    A=X.Arithmetic(53);V=X.Score(A,tuple(A.point(x) for x in a))
    def value(j):
        z=F(256-j,256)**miss
        for x in a:z*=F(256-j,256)+F(j,256)/x
        return z
    j,ok=V.gate(H,miss)
    if ok:assert value(j)==max(value(j0) for j0 in range(256));gate+=1
    for z in range(3):
        i=r.randrange(256);j=r.randrange(256);c=r.randrange(-3,4);d=r.randrange(-3,4)
        v=V.compare((H,miss,i,c),(H,miss,j,d))
        x=value(i)*F(2)**(-8*c);y=value(j)*F(2)**(-8*d)
        assert v is None or v==((x>y)-(x<y));certs+=v is not None
print(json.dumps(dict(arithmetic=arith,generic_key_cases=cases,subset_controls=subsets,partial_bound_controls=partial,exact_closure_controls=closure,gate_optima_certified=gate,score_rank_certified=certs)))
