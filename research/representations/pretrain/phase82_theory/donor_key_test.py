"""Constructed source-only exact controls, no actual corpus."""
from donor_key_structure import *
from donor_key_learning import *
from itertools import product
from random import Random
from time import perf_counter
import json,resource

A=(0,1)
def base(h,y):return F(1,len(A))if y in A else F(0)
def allwords(n):return tuple(bytes(x)for x in product(A,repeat=n))
def indep(L,M):
    B=Counter()
    for w,m in zip(L.docs,L.weights):atom(B,observer_prefix(M,w,base,A)*len(A)**len(w),m)
    return B
def all_models(L,u,cap):
    P=Partial((-2,)*len(L.profiles),(L.full,),b'',0,u,u)
    Q=[P]
    while Q:
        p=Q.pop()
        if p.fee_lower(L)>cap:continue
        if not p.pending:
            t,k=read_tree(p.prefix)
            assert k==len(p.prefix)
            yield L.old.add(u,t),p
        else:Q.extend(children(L,p))

def ordinary():
    r=Random(53);count=0;posterior=0;proper=0
    for j in range(16):
        docs=tuple(bytes(r.randrange(2)for _ in range(r.randrange(1,8)))for _ in range(3))
        M=Model(b'x',r.randrange(1,9),(2,1))
        q=Predicate(0,1,0);v=Predicate(1,1,2)
        if j%2:M=M.add(2,(v,(q,-1,0),0))
        L=Ledger(docs,M,base)
        assert cmp(L.oldraw,indep(L,M))==0
        for _ in range(5):
            q=Predicate(0,r.randrange(1,3),r.randrange(2));v=Predicate(1,1,2)
            T=canonical_tree((q,(v,r.randrange(-1,2),r.randrange(-1,2)),r.randrange(-1,2)))
            u=r.randrange(1,5);N=M.add(u,T)
            try:Y=L.labels(N.heads[-1][1])
            except ValueError:continue # a requested outside quotient can differ on a constant/absent feature
            assert cmp(L.raw(Y,u),indep(L,N))==0
            C=Counter()
            for x in set(Y):
                if x>=0:C=bag_add(C,L.class_aux(sum(1<<p for p,z in enumerate(Y)if z==x),u))
            V=bag_add(L.raw(Y,u),minus(L.oldraw))
            assert cmp(V,C)>=0
            posterior+=1;count+=1
        for n in range(1,5):
            assert sum(observer_prefix(M,w,base,A)for w in allwords(n))==1
            proper+=1
    return dict(raw=count,posterior_lower=posterior,proper=proper)

def exact_search_control():
    docs=(b'\x00\x00\x01\x00\x00',b'\x01\x00\x01\x01',b'\x00\x01\x01\x00')
    menu=(Predicate(0,1,0),Predicate(0,2,1),Predicate(1,1,2))
    M=Model(b'x',3,(1,1)).add(1,(menu[0],0,-1))
    # Prior determined hard cap: 2 binary split records + 3 leaf bytes +
    # enough for any indicated aliases, fixed one-byte ticket menu.
    cap=M.fixed_add_fee+1+2*4+3+2
    L=Ledger(docs,M,base,menu,weights=(96,80,64))
    direct=M;best=L.oldpaid;N=0;bchecks=0
    initial=Partial((-2,)*len(L.profiles),(L.full,),b'',0,1,3)
    U=raw_bound(L,initial)
    for u in range(1,4):
        for X,P in all_models(L,u,cap):
            N+=1;v=fee(indep(L,X),len(X.wire()))
            assert cmp(v,U)<=0;bchecks+=1
            if cmp(v,best)>0:direct=X;best=v
    t=perf_counter();Y,S=fit_joint(L,cap,3);secs=perf_counter()-t
    assert S['complete'] and cmp(fee(indep(L,Y),len(Y.wire())),best)==0
    # Strict byte cap and bounded cutoff must give safe bound.
    Z,T=fit_joint(L,cap,3,boxes=1)
    assert F(T['upper_bits'])>=enclosure(best)[0]
    # Independently maximize full posterior auxiliary over unique leaves.
    Z,Q=best_auxiliary(L,2,cap);V=Counter();N0=0
    for X,P in all_models(L,2,cap):
        # no alias records, unique key classes: all active leaves distinct
        def leaves(t):return [t]if type(t)is int else leaves(t[1])+leaves(t[2])
        a=[x for x in leaves(X.heads[-1][1])if x>=0]
        if len(set(a))<len(a):continue
        N0+=1;R=Counter()
        for c in set(P.labels):
            if c>=0:R=bag_add(R,L.class_aux(sum(1<<p for p,q in enumerate(P.labels)if q==c),2))
        R=fee(R,len(X.wire())-len(M.wire()))
        if cmp(R,V)>0:V=R
    if Z!=M:
        Y=L.labels(Z.heads[-1][1]);R=Counter()
        for c in set(Y):
            if c>=0:R=bag_add(R,L.class_aux(sum(1<<p for p,q in enumerate(Y)if q==c),2))
        R=fee(R,len(Z.wire())-len(M.wire()))
        assert cmp(R,V)==0
    else:assert cmp(V,Counter())==0
    return dict(direct_models=N,root_upper_checks=bchecks,search_seconds=secs,search=S,auxiliary_direct=N0,auxiliary=Q)

if __name__=='__main__':
    s=perf_counter();x=ordinary();print('OR',x,flush=True)
    y=exact_search_control();print(json.dumps(dict(ordinary=x,exact=y,total_seconds=perf_counter()-s,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2))
