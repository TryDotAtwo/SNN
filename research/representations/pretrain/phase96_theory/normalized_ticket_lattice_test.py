"""Source-only exact generic finite lattice and actual NGD1 adapter controls."""
from normalized_ticket_lattice import *
from neutral_grid_lattice_adapter import fit,problem
from neutral_donor_grid_test import words,base
from neutral_donor_grid import Plan
from donor_role_key import role_canonical
from random import Random
from time import perf_counter
import json,resource

def exhaustive(P,menus,cap=None):
    M=P.normalize(menus);best=None;value=None;n=0
    if M is None:return None,None,0
    for v in product(*M.values()):
        V=dict(zip(M,v));fee0=min(A.price(V)for A in P.modes)
        if cap is not None and fee0>cap:continue
        R=P.cost(V);n+=1
        if value is None or cmp(R,value)<0:best,value=V,R
    return best,value,n

def random_control():
    r=Random(82);cases=0;tuples=0;thresholds=0;telescopes=0;refused=0
    for z in range(26):
        n=r.randrange(1,5);C={i:r.randrange(1,5)for i in range(n)}
        menus={i:tuple(sorted(set((C[i],)+tuple(r.randrange(0,8)for _ in range(3)))))for i in C}
        J={i:F(r.randrange(0,5),2)for i in C}
        rows=[(F(r.randrange(1,7),r.randrange(1,4)),{i:F(r.randrange(0,5),r.randrange(1,4))for i in C},F(r.randrange(1,5),2))for j in range(n+1)]
        # Ensure declared count-total necessity; synthetic objective, not
        # a claimed actual probabilistic posterior.
        rows.append((F(1),{},sum(J.values())))
        price={(i,v):r.randrange(1,5)for i in C for v in menus[i]}
        # Actual abstract tariffs (positive finite record lengths); second
        # mode has shared extra header byte if any value>4.
        A=Mode(7,lambda i,v:price[i,v],lambda V:0,lambda M:0,'field')
        B=Mode(5,lambda i,v:1+ul(v),lambda V:1+int(any(v>4 for v in V.values())),lambda M:1+int(any(min(v)>4 for v in M.values())),'header')
        P=Problem(C,J,rows,(A,B),min(A.price(C),B.price(C)))
        Q=P.normalize(menus)
        for mode in range(2):
            E=Lattice(P,Q,mode)
            for v in product(*Q.values()):
                V=dict(zip(Q,v));S=E.subset(V);assert E.values(S)==V
                R=bag_add(P.negQ(V),constant(8*(E.relaxed_fee(S)-P.bytes)))
                assert cmp(E.cost(S),R)==0;telescopes+=1
        cap=r.randrange(max(1,P.bytes-3),P.bytes+4)
        R,V,N=exhaustive(P,menus,cap);tuples+=N
        W,T=minimize(P,menus,cap,route='cut')
        assert T['complete'] and (W is None)==(R is None)
        if W is not None:assert cmp(P.cost(W),V)==0
        thresholds+=T['cut_calls']
        X,U=minimize(P,menus,cap,route='auto');assert U['complete']and(X is None)==(R is None)
        if X is not None:assert cmp(P.cost(X),V)==0
        X,S=minimize(P,menus,cap,boxes=0)
        if V is not None:assert F(S['auxiliary_lower'])<=enclosure(V)[1]
        refused+=1;cases+=1
    return dict(cases=cases,direct_feasible=tuples,telescoping_checks=telescopes,threshold_cuts=thresholds,refusal=refused)

def coupled_size():
    # One genuinely coupled denominator across many tied variables. Exact
    # independent sum DP gives reference without enumerating Cartesian.
    n=10;C={i:1 for i in range(n)};menus={i:tuple(range(1,7))for i in C}
    J={i:F(i+1,2)for i in C};rows=((F(5),{i:1 for i in C},sum(J.values())+F(3)),)
    A=Mode(4,lambda i,v:ul(v),lambda V:0,lambda M:0,'dense')
    t=perf_counter();P=Problem(C,J,rows,(A,),A.price(C));start=perf_counter()
    V,S=minimize(P,menus,route='auto');end=perf_counter();assert S['complete']
    best={0:(Counter(),())};work=0
    for i in C:
        D={}
        for s,(a,q)in best.items():
            for v in menus[i]:
                x=s+v;z=a.copy();atom(z,F(1,v),J[i])
                if x not in D or cmp(z,D[x][0])<0:D[x]=z,q+(v,)
                work+=1
        best=D
    R=None;W=None
    for s,(a,q)in best.items():
        X=dict(zip(C,q));z=P.cost(X)
        if R is None or cmp(z,R)<0:R=z;W=X
    assert cmp(P.cost(V),R)==0
    return dict(cartesian=prod(map(len,menus.values())),threshold_variables=sum(len(x)-1 for x in menus.values()),auto_seconds=end-start,prepare_seconds=start-t,reference_dp_work=work,reference_seconds=perf_counter()-end,chosen=V,stats=S)

def direct_fallback():
    C={0:1};J={0:F(1)};rows=((F(2),{0:F(1)},F(3)),)
    A=Mode(4,lambda i,v:ul(v),lambda V:0,lambda M:0)
    P=Problem(C,J,rows,(A,),A.price(C),Budget(records=20))
    M={0:tuple(range(1,101))}
    V,S=minimize(P,M)
    assert S['complete']and S['routes'].get('stream direct')==1 and S['direct_tuples']==100
    return S

def grid_control():
    old=Model(b'U2',3,(1,1)).add(2,(Predicate(0,1,0),0,1));t=role_canonical((Predicate(0,1,0),0,1))
    docs=(b'\x00\x01\x00\x00\x01',b'\x01\x01\x00\x01',b'\x00\x00\x00\x01')
    L=Ledger(docs,old,base,weights=(120,150,110));P=Plan(L,3,t);X=P.neutral
    M={c:(0,1,2,3,8)for c in range(X.size)};cap=len(X.wire())+3
    V,Y,S=fit(P,X,M,cap);assert S['complete']
    E=problem(P,X,P.posterior(X),M);W,R,n=exhaustive(E,M,L.cap(cap))
    assert W is not None and Y is not None
    D={c:Y.tickets(c)for c in M};assert cmp(E.cost(D),R)==0
    return dict(direct_feasible=n,selected_bytes=len(Y.wire()),raw_scored=S['actual_raw_trials'],actual_positive=V!=old,stats=S)

if __name__=='__main__':
    t=perf_counter();a=random_control();print('random',a,flush=True);b=coupled_size();print('coupled',b,flush=True);c=direct_fallback();d=grid_control();print(json.dumps(dict(random=a,coupled=b,fallback=c,actual_grid=d,total_seconds=perf_counter()-t,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2))
