from mixture_global import *
from mixture_gates import *
from mixture_test import points
from random import Random
from itertools import product
import json
def run():
    R=Random(612);S=Counter()
    for rep in range(75):
        J=R.randrange(2,5);D=R.randrange(1,7);T=R.randrange(1,4)
        rows=[]
        for i in range(R.randrange(1,5)):
            p=tuple(F(R.randrange(9),8)for j in range(J))
            b=tuple(R.randrange(-2,3)for j in range(J))
            C=tuple(tuple(R.randrange(-1,2)for t in range(T))for j in range(J))
            rows.append((p,b,C,1+R.randrange(2)))
        Q=Gates(rows,D);gL=tuple(-R.randrange(2)for _ in range(T));gU=tuple(R.randrange(2)for _ in range(T))
        G=list(product(*(range(a,b+1)for a,b in zip(gL,gU))))
        l=(0,)*J;u=tuple(R.randrange(1,D+1)for j in range(J));B=box(l,u,D)
        if B is None:continue
        l,u=B;K=points(l,u,D);g0=tuple((a+b)//2 for a,b in zip(gL,gU))
        A=Q.intervals(gL,gU,g0);L=Counter();e=robust_envelope(Q,A,l,u,center(l,u,D),L)
        V={(k,g):Q.likelihood(k,g)for k in K for g in G}
        if e is None:assert max(V.values())==0;S['zero_boxes']+=1
        else:
            p,z,c=e
            for (k,g),v in V.items():
                assert v<=p*(z+dot(c,k))**Q.W;S['joint_envelope_points']+=1
        for p,a,b,_,w in A:
            # Exact independent interval endpoint oracle, not assumed tied realized.
            mx=max(dot(tuple(x*y for x,y in zip(p,d)),k)/dot(d,k)for k in K for d in product(*(tuple(set((x,y)))for x,y in zip(a,b))))
            assert robust_row(p,a,b,l,u,D,0,L)>=mx
            assert robust_row(p,a,b,l,u,D,1,L)>=mx
            assert robust_row(p,a,b,l,u,D,len(K)*(1<<J)+1,L)==mx
            S['robust_row_maxima']+=1
        W=OwnerWire(AdditiveWire.active([R.randrange(1,15)for j in range(J)],D,
                        common=2,native=[False]+[True]*(J-1),shared_header=3),
                    [R.choice([None]+list(range(J)))for _ in range(T)],
                    [{s:0 if s==0 else R.randrange(1,9)for s in range(a,b+1)}for a,b in zip(gL,gU)])
        W0=W.lower_wire(gL,gU);cheap=W.cheapest(gL,gU)
        for k in K:
            assert W.cost(k,cheap)==W0.cost(k)==min(W.cost(k,g)for g in G)
            S['wire_minima']+=1
        cap=None if R.randrange(2)else R.randrange(28)
        Z=[v*factor(W.cost(k,g))for (k,g),v in V.items()if cap is None or W.cost(k,g)<=cap]
        opt=max(Z)if Z else None
        a=solve_joint(Q,W,gL,gU,l,u,cap,max_nodes=1,ratio_steps=2,envelope_pairs=10)
        if opt is None:
            if a['certified']:assert a['infeasible']
        else:assert not a['infeasible'] and (a['lower'] is None or a['lower']<=opt)and a['upper']>=opt
        S['honest_cutoffs']+=int(not a['certified'])
        q=solve_joint(Q,W,gL,gU,l,u,cap,max_nodes=2*len(K)*len(G)+1,ratio_steps=2,envelope_pairs=200)
        assert q['certified']and q['lower']==q['upper']==opt and q['infeasible']==(opt is None)
        if opt is not None:
            k,g=q['state'];assert Q.likelihood(k,g)*factor(W.cost(k,g))==opt
            assert cap is None or W.cost(k,g)<=cap
        S['joint_optima']+=1;S['infeasible']+=int(opt is None);S['boxes']+=q['ledger']['boxes']
        S['gauge_collapses']+=q['ledger'].get('gauge_collapses',0)
        R0=GateCallbackWire(W.cost,W.lower)
        z=solve_joint(Q,R0,gL,gU,l,u,cap,max_nodes=2*len(K)*len(G)+1,ratio_steps=0)
        assert z['certified']and z['lower']==opt and z['infeasible']==(opt is None)
        S['callback_optima']+=1
    # Gauge collapse explicit: theta0 same in every active column, theta1 tied
    # oppositely useful across rows (actual max can differ from per-row robust).
    Q=Gates([((F(3,4),F(1,4)),(0,0),((1,1),(1,0)),6),
             ((F(1,4),F(3,4)),(0,0),((2,1),(2,0)),6)],8)
    W=OwnerWire(AdditiveWire.active([0,0],8),[None,0],
               [{-1:7,0:0,1:3},{-1:2,0:0,1:2}])
    gL=(-1,-1);gU=(1,1);K=points((0,0),(8,8),8);G=list(product(range(-1,2),repeat=2))
    opt=max(Q.likelihood(k,g)*factor(W.cost(k,g))for k in K for g in G)
    z=solve_joint(Q,W,gL,gU,max_nodes=2*len(K)*len(G)+1,envelope_pairs=1000)
    assert z['certified'] and z['lower']==opt and z['ledger']['gauge_collapses']>=1
    assert z['state'][1][0]==0
    # All-zero row still yields feasible zero score and no false infeasible
    # status when initial box candidate over cap.
    Z=Gates([((0,0),(0,0),((0,),(0,)),1)],1)
    W=OwnerWire(AdditiveWire.active([9,0],1),[None],[{0:0}])
    z=solve_joint(Z,W,(0,),(0,),cap=0,max_nodes=3)
    assert z['certified']and not z['infeasible']and z['lower']==0 and z['state'][0]==(0,1)
    return dict(S,explicit_gauge_and_zero=True)
if __name__=='__main__':print(json.dumps(run(),sort_keys=True))
