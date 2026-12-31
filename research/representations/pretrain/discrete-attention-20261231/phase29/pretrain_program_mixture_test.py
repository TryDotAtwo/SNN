from mixture_global import *
from mixture_laminar import *
from random import Random
import json,time

def points(l,u,D):
    def gen(i,r,k):
        if i==len(l):
            if r==0:yield k
            return
        for v in range(max(l[i],r-sum(u[i+1:])),min(u[i],r-sum(l[i+1:]))+1):
            yield from gen(i+1,r-v,k+(v,))
    return list(gen(0,D,()))
def finite_best(M,W,l,u,cap=None):
    R=[(M.score(k,W,cap),k)for k in points(l,u,M.D)]
    R=[(z,k)for z,k in R if z is not None]
    return max(R,key=lambda r:r[0])if R else (None,None)

def bounds():
    R=Random(27);S=Counter()
    for rep in range(170):
        J=R.randrange(2,6);D=R.randrange(2,9)
        l=[R.randrange(D+1)if R.randrange(6)==0 else 0 for _ in range(J)]
        u=[R.randrange(a,D+1)for a in l]
        B=box(l,u,D)
        if B is None:continue
        l,u=B;G=points(l,u,D);assert G
        rows=[]
        for i in range(1+R.randrange(6)):
            p=tuple(F(R.randrange(9),8)for j in range(J))
            d=tuple(F(2)**R.randrange(-3,4)for j in range(J))
            rows.append((p,d,1+R.randrange(3)))
        M=Mix(rows,D);L=Counter();a=center(l,u,D);e=envelope(M,l,u,a,L)
        E=[M.likelihood(k)for k in G]
        if e is None:assert max(E)==0;S['zero_boxes']+=1
        else:
            p,g,c=e
            for k,z in zip(G,E):
                assert g+dot(c,k)>=0 and z<=p*(g+dot(c,k))**M.W
                S['envelope_points']+=1
            W=AdditiveWire([[0]+[R.randrange(3,25)for t in range(D)]for j in range(J)],
                           native=[bool(R.randrange(2))for j in range(J)],shared_header=R.randrange(8),common=2)
            cap=None if R.randrange(2)else R.randrange(35)
            ok,ub,w=envelope_wire(M,e,l,u,W,cap,100000,L);assert ok
            T=[]
            for k in G:
                b=W.cost(k)
                if cap is None or b<=cap:T.append((min(F(1),p*(g+dot(c,k))**M.W)*factor(b),k))
            if not T:assert ub is None and w is None
            else:assert ub==max(t[0]for t in T)
            S['priced_envelopes']+=1
        for n,d,w in M.R:
            z=max(dot(n,k)/dot(d,k)for k in G)
            assert row_max(n,d,l,u,D,0,L)>=z
            assert row_max(n,d,l,u,D,1,L)>=z
            assert row_max(n,d,l,u,D,len(G)+1,L)==z
            S['row_maxima']+=1
    return dict(S)

def generic():
    R=Random(772);S=Counter()
    for rep in range(100):
        J=R.randrange(2,5);D=R.randrange(1,8)
        M=Mix([(tuple(F(R.randrange(9),8)for j in range(J)),
                tuple(F(2)**R.randrange(-3,4)for j in range(J)),1+R.randrange(2))for i in range(1+R.randrange(6))],D)
        W=AdditiveWire([[0]+[R.randrange(2,21)for t in range(D)]for j in range(J)],
            native=[bool(R.randrange(2))for j in range(J)],shared_header=R.randrange(8),common=R.randrange(5))
        l=(0,)*J;u=tuple(R.randrange(1,D+1)for j in range(J))
        B=box(l,u,D)
        if B is None:continue
        l,u=B;G=points(l,u,D);cap=None if R.randrange(2)else R.randrange(35)
        z,k=finite_best(M,W,l,u,cap)
        a=solve(M,W,l,u,cap,max_nodes=1,ratio_steps=1,envelope_pairs=10,try_laminar=False)
        if z is None:
            if a['certified']:assert a['infeasible']
        else:
            assert not a['infeasible'] and (a['lower'] is None or a['lower']<=z) and a['upper']>=z
        if not a['certified']:S['honest_cutoffs']+=1
        b=solve(M,W,l,u,cap,max_nodes=2*len(G)+1,ratio_steps=2,envelope_pairs=1000,try_laminar=False)
        assert b['certified'] and b['infeasible']==(z is None) and b['lower']==b['upper']==z
        if z is not None:assert M.score(b['tickets'],W,cap)==z
        S['exact_optima']+=1;S['infeasible']+=int(z is None);S['boxes']+=b['ledger'].get('boxes',0)
        S['envelope_aborts']+=a['ledger'].get('envelope_aborted',0)
        # Equal score under generic codec callback lacking additive envelope.
        X=CallbackWire(W.cost,W.lower)
        c=solve(M,X,l,u,cap,max_nodes=2*len(G)+1,ratio_steps=0,try_laminar=False)
        assert c['certified'] and c['lower']==z and c['infeasible']==(z is None)
        S['callback_optima']+=1
    return dict(S)

def local_unit(M,W,k,l,u):
    z=M.score(k,W)
    if not z:return False
    for i in range(M.J):
        if k[i]<=l[i]:continue
        for j in range(M.J):
            if j==i or k[j]>=u[j]:continue
            a=list(k);a[i]-=1;a[j]+=1
            if M.score(tuple(a),W)>z:return False
    return True
def laminar_test():
    R=Random(115);S=Counter();J=5;sets=({1,2,3,4},{1,2},{3,4},{1},{2},{3},{4},{0})
    for rep in range(48):
        D=R.randrange(2,7);rows=[]
        for A in sets:
            x,y=F(R.randrange(1,8),8),F(R.randrange(1,8),8)
            d,e=(F(1),F(1))if rep%2 else (F(2)**R.randrange(-2,3),F(2)**R.randrange(-2,3))
            rows.append((tuple(x if j in A else y for j in range(J)),
                         tuple(d if j in A else e for j in range(J)),1+R.randrange(2)))
        M=Mix(rows,D);T=laminar(M);assert T is not None
        if rep%2:
            W=AdditiveWire([[R0*t for t in range(D+1)]for R0 in [R.randrange(8)for j in range(J)]])
            cap=None;assert exchange_certificate(M,T,W,(0,)*J,(D,)*J)
        else:
            W=AdditiveWire.active([R.randrange(20)for j in range(J)],D,native=[False,True,True,True,True],shared_header=8)
            cap=None if R.randrange(2)else R.randrange(35)
        l,u=(0,)*J,(D,)*J;z,k=finite_best(M,W,l,u,cap)
        a=solve(M,W,l,u,cap,max_nodes=1,envelope_pairs=100000)
        assert a['certified'] and a['lower']==z and a['infeasible']==(z is None)and a['ledger']['laminar_complete']
        S['laminar_optima']+=1
        if rep%2:
            for h in points(l,u,D):
                if local_unit(M,W,h,l,u):
                    assert M.score(h,W)==z;S['exchange_local_optima']+=1
    # Crossing raw group split families no false specialization.
    m=Mix([(tuple(F(3,4)if j in A else F(1,4)for j in range(4)),(1,)*4,1)
           for A in ({1,2},{2,3})],6)
    assert laminar(m) is None
    return dict(S)
def trap():
    D=256;b=F(1,4*D)
    M=Mix([((F(3,4),F(1,2),F(1,4)),(1,1,1),1),
           ((F(1,4),F(1,2),F(3,4)),(1,1,1),1),
           ((F(1,2),F(1,2)+b,F(1,2)),(1,1,1),1),
           ((F(1,2),F(1,2)-b,F(1,2)),(1,1,1),1)],D)
    W=AdditiveWire.active([0,0,0],D);k=(64,128,64);g=(128,0,128);N=0
    assert M.score(g,W)==F(1,16)>M.score(k,W)
    for i in range(3):
        for j in range(3):
            if i==j:continue
            for t in range(1,k[i]+1):
                h=list(k);h[i]-=t;h[j]+=t
                assert M.score(tuple(h),W)<M.score(k,W);N+=1
    st=time.perf_counter();a=solve(M,W,seed=k,max_nodes=2000,try_laminar=False);sec=time.perf_counter()-st
    assert a['lower']<=F(1,16)<=a['upper']
    # Known proper analytic optimum used only to check rational global certificate.
    c=solve(M,W,seed=g,max_nodes=1,try_laminar=False)
    assert c['certified'] and c['lower']==F(1,16)
    # Normalized two expert valley, with dyadic gates and proper probabilities.
    Q=Mix([((F(3,4),F(1,2)),(F(1,8),1),1),((F(1,2),F(7,8)),(1,F(1,8)),1)],D)
    V=AdditiveWire.active([0,0],D)
    assert Q.likelihood((0,D))==F(7,16)>Q.likelihood((D,0))==F(3,8)>Q.likelihood((D//2,D//2))==F(247,864)
    assert Q.likelihood((D-1,1))<Q.likelihood((D,0))
    z,k0=finite_best(Q,V,(0,0),(D,D))
    t=solve(Q,V,seed=(D,0),max_nodes=513,ratio_steps=3,envelope_pairs=100000)
    assert t['certified'] and t['lower']==z
    # Actual WGA-like 5B native entry (2B start/length,1B rel,2B tickets),
    # base common. Every code-saving pair removes a or c; primary ratio<=63/64
    # and secondary cannot improve. Derived replication threshold preserves trap.
    r=F(63,64);a0,b0=0,1
    while r**b0>=factor(40):a0,b0=b0,2*b0
    while b0-a0>1:
        q=(a0+b0)//2
        if r**q<factor(40):b0=q
        else:a0=q
    assert r**b0<factor(40)<=r**(b0-1)
    return dict(strict_pair_neighbours=N,actual_5byte_active_trap_repeat=b0,known_global_certificate_one_box=True,
       global_from_local_trap_certified=a['certified'],global_from_local_boxes=a['ledger'].get('boxes',0),global_from_local_cpu_sec=sec,
       normalized_worse_endpoint_strict_local=True,normalized_exact_global_tickets=t['tickets'])
def dominance_test():
    D=7;M=Mix([((F(1,3),F(1,3),F(2,3)),(1,1,1),1),((F(2,3),F(2,3),F(1,4)),(2,2,1),1)],D)
    W=AdditiveWire.active([5,10,8],D,native=[True,True,False],shared_header=6)
    l,u=(0,0,0),(D,D,D)
    assert uniform_transfer_dominance(M,W,0,1,l,u)
    for k in points(l,u,D):
        z=(k[0]+k[1],0,k[2]);assert M.score(z,W)>=M.score(k,W)
    # Strict realized p_a>p_b but different gate strength can hurt.
    Q=Mix([((F(3,5),F(1,2),F(9,10)),(8,1,1),1)],2)
    V=AdditiveWire.active([0,0,0],2)
    assert Q.likelihood((1,0,1))<Q.likelihood((0,1,1))
    assert not uniform_transfer_dominance(Q,V,0,1,(0,0,0),(2,2,2))
    return True
def run():return dict(bounds=bounds(),generic=generic(),laminar=laminar_test(),counterexamples=trap(),dominance=dominance_test())
if __name__=='__main__':print(json.dumps(run(),sort_keys=True))
