from mixture_global import *
from mixture_gates import *
from mixture_test import points,finite_best
from fractions import Fraction as F
from random import Random
from itertools import product as cart
import mixture_power as B
import json

def run():
    R=Random(19);S=Counter()
    for _ in range(55):
        J=R.randrange(2,5);D=R.randrange(1,7);T=2
        M=Mix([(tuple(F(R.randrange(9),8)for j in range(J)),
                tuple(F(2)**R.randrange(-3,4)for j in range(J)),1+R.randrange(4))for i in range(1+R.randrange(6))],D)
        W=AdditiveWire.active([R.randrange(15)for j in range(J)],D,native=[False]+[True]*(J-1),shared_header=4)
        l,u=(0,)*J,(D,)*J;K=points(l,u,D);cap=None if R.randrange(2)else R.randrange(30)
        v,k=finite_best(M,W,l,u,cap)
        z=solve(M,W,l,u,cap,max_nodes=2*len(K)+1,ratio_steps=2,envelope_pairs=1000,backend=B)
        assert z['certified']and z['infeasible']==(v is None)
        if v is not None:assert z['lower'].fraction()==v
        S['fixed_power_optima']+=1
        Q=Gates([(tuple(F(R.randrange(9),8)for j in range(J)),tuple(R.randrange(-2,3)for j in range(J)),
                  tuple(tuple(R.randrange(-1,2)for t in range(T))for j in range(J)),1+R.randrange(3))for i in range(R.randrange(1,4))],D)
        A=Q.canonical();G=list(cart(range(-1,2),repeat=T));W=OwnerWire(W,[None,1],[{-1:2,0:0,1:2},{-1:1,0:0,1:1}])
        Z=[]
        for k in K:
            for g in G:
                a=Q.likelihood(k,g);assert a==A.likelihood(k,g)
                if cap is None or W.cost(k,g)<=cap:Z.append(a*factor(W.cost(k,g)))
                S['canonical_equalities']+=1
        v=max(Z)if Z else None
        q=solve_joint(Q,W,(-1,-1),(1,1),l,u,cap,max_nodes=2*len(K)*len(G)+1,
                      ratio_steps=2,envelope_pairs=300,backend=B)
        assert q['certified']and q['infeasible']==(v is None)
        if v is not None:assert q['lower'].fraction()==v
        S['joint_power_optima']+=1
    # Duplicate exact rows up to arbitrary shared exponent offset.
    p=(F(3,4),F(1,4));Q=Gates([(p,(0,1),((0,1),(1,2)),2),
       (p,(3,4),((5,0),(6,1)),3)],5);A=Q.canonical();assert len(A.R)==1 and A.W==5
    for k in points((0,0),(5,5),5):
        for g in cart(range(-1,2),repeat=2):assert Q.likelihood(k,g)==A.likelihood(k,g)
    # Common active gauge where original first component forced zero.
    Q=Gates([((F(1,2),F(1,3),F(2,3)),(0,3,5),((0,),(4,),(4,)),1)],5)
    R=Q.intervals((-4,),(4,),(0,),(0,5,5));p,L,U,_,w=R[0]
    assert L[1]==U[1]and L[2]==U[2] # no artificial common-exponent uncertainty
    # Large multiplicity compact representation only; no huge integer likelihood.
    t=B.product(((F(1,2),10**9),(F(3,4),2*10**9)),16)
    s=B.product(((F(1,4),10**9),(F(3,2),2*10**9)),16)
    # Exercise exact power comparator on equal factorized values by cancellation.
    a=B.product(((F(1,2),10**9),(F(3,4),2*10**9)),16)
    assert t==a and t<s
    return dict(S,duplicate_and_active_gauge=True,large_factor_ledger=t.ledger())
if __name__=='__main__':print(json.dumps(run(),sort_keys=True))
