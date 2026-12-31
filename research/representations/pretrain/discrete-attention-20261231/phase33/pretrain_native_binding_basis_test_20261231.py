from random import Random
from itertools import product
from fractions import Fraction as F
from collections import Counter
import json
from basis import *

rng=Random(6722)
ncases=160;cases_possible=0;identcheck=0;budgetcheck=0;caps=0;wirechecks=0;queries=0
for z in range(ncases):
    m=rng.randrange(0,9);n=rng.randrange(1,10)
    F0=tuple(tuple(rng.randrange(4) for j in range(n)) for i in range(m))
    true=rng.randrange(1<<m);labels=tuple(tuple(F0[f][i] for f in bits(true)) for i in range(n))
    allpairs=[(i,j) for i in range(n) for j in range(i)]
    P=[(i,j) for i,j in allpairs if labels[i]==labels[j] and rng.randrange(2)]
    N=[(i,j) for i,j in allpairs if labels[i]!=labels[j] and rng.randrange(2)]
    if z%4==0 and allpairs:
        i,j=rng.choice(allpairs);(N if labels[i]==labels[j] else P).append((i,j))
    b=compile_basis(F0,P,N,points=n);cost=tuple(rng.randrange(13) for _ in range(m))
    def fit(S):
        a=lambda i,j:all(F0[f][i]==F0[f][j] for f in bits(S))
        return all(a(i,j) for i,j in P) and all(not a(i,j) for i,j in N)
    M=[S for S in range(1<<m) if fit(S)]
    assert b.impossible==(not M)
    assert M==[S for S in range(1<<m) if not b.impossible and not(S&~b.admissible) and all(S&c for c in b.constraints)]
    v=solve(b,cost)
    assert v['possible']==bool(M)
    if not M:continue
    cases_possible+=1
    opt=min(sum(cost[f] for f in bits(S)) for S in M)
    assert v['exact'] and v['lower']==v['upper']==opt and v['witness'] in M
    for cap in (0,1,3):
        r=solve(b,cost,cap)
        assert r['lower']<=opt<=r['upper'] and r['nodes']<=cap and r['witness'] in M;caps+=1
    # mandatory/forbidden/extra covers compare all masks
    mandatory=rng.randrange(1<<m);forbidden=rng.randrange(1<<m);extra=(rng.randrange(1<<m),)
    L=[S for S in M if not(S&forbidden) and not(mandatory&~S) and all(S&c for c in extra)]
    r=solve(b,cost,mandatory=mandatory,forbidden=forbidden,extra=extra)
    assert r['possible']==bool(L)
    if L:assert r['upper']==r['lower']==min(sum(cost[f] for f in bits(S)) for S in L)
    queries+=1
    for _ in range(5):
        x=tuple(rng.randrange(4) for f in range(m));y=tuple(rng.randrange(4) for f in range(m))
        A=[S for S in M if all(x[f]==y[f] for f in bits(S))]
        D=[S for S in M if S not in A];status='ambiguous' if A and D else 'forced_alias' if A else 'forced_distinct'
        r=identify(b,x,y);assert r['status']==status
        if status=='ambiguous':assert r['alias'] in A and r['distinct'] in D
        identcheck+=1
        B=rng.randrange(20)
        aa=[S for S in A if sum(cost[f] for f in bits(S))<=B];dd=[S for S in D if sum(cost[f] for f in bits(S))<=B]
        status='ambiguous' if aa and dd else 'forced_alias' if aa else 'forced_distinct' if dd else 'no_fitting_key'
        r=identify_budget(b,x,y,cost,B)
        assert r['status']==status;budgetcheck+=1
        r=identify_budget(b,x,y,cost,B,cap=0)
        assert r['status'] in (status,'unresolved');budgetcheck+=1
    cod=tuple(bytes([f+1])*(1+rng.randrange(7)) for f in range(m))
    for shared in (False,True):
        q=KeyCodec(cod,shared);v=q.select(b)
        modes=('full','index','bitmap') if shared else ('full',)
        target=min(len(q.pack(S,mode))*8 for S in M for mode in modes)
        assert v['exact'] and v['lower_bits']==v['upper_bits']==target and q.unpack(v['wire']) in M
        wirechecks+=1

slotchecks=100
for z in range(slotchecks):
    A=[tuple(rng.randrange(8) for _ in range(rng.randrange(5))) for i in range(rng.randrange(0,14))]
    p=allocate_slots(A);first={};last={}
    for t,row in enumerate(A):
        for b in row:first.setdefault(b,t);last[b]=t
    peak=max((sum(first[b]<=t<=last[b] for b in first) for t in range(len(A))),default=0)
    assert p['slots']==peak
    live={};slot={}
    for row,(birth,read,death) in zip(A,p['program']):
        for b,s in birth:
            assert b not in live and s not in slot
            live[b]=s;slot[s]=b
        assert tuple(live[b] for b in row)==read
        for b,s in death:assert live.pop(b)==s and slot.pop(s)==b
    assert not live
N=5;k=3;C=Counter()
for cho in product(*(range(N-i) for i in range(k))):
    it=iter(cho);l=LazyInjection(N,lambda n:next(it));out=tuple(l.take() for _ in range(k));C[out]+=1
assert len(C)==N*(N-1)*(N-2) and set(C.values())=={1}
print(json.dumps({'matrix_cases':ncases,'possible_cases':cases_possible,'min_bound_cap_controls':caps,'constraint_variant_controls':queries,'unbounded_identification_controls':identcheck,'cost_budget_identification_controls':budgetcheck,'physical_wire_minimum_controls':wirechecks,'slot_allocation_controls':slotchecks,'exact_injection_draw_sequences':sum(C.values())}))
