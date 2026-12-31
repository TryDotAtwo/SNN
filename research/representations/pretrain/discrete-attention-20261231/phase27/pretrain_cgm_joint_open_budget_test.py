from cgm_groups import *
from cgm_group_budget import *
from random import Random
import json

def transforms():
    R=Random(71);n=0
    for _ in range(100):
        sizes=tuple(R.randrange(1,4)for i in range(R.randrange(0,5)))
        G=list(product(*(range(s)for s in sizes)));cap=R.randrange(20,121)
        V={q:pareto({c:(F(R.randrange(0,30),7),(q,c))for c in sorted({R.randrange(cap+1)for _ in range(5)})})for q in G}
        C=8*R.randrange(1,5);t=R.randrange(C+9);L=Counter()
        H=transform_budget(V,sizes,modes(C,t),cap,L)
        for q in G:
            A={}
            for y,R0 in V.items():
                b=allocated(C,t,sum(a!=b for a,b in zip(q,y)))
                for c,r in R0.items():
                    if c+b<=cap:put(A,c+b,r)
            assert H[q]==pareto(A)
            n+=1
    return n

def brute(P,B,charge):
    G=list(product(*(range(q)for q in P.sizes)));z=None;ans=None;bits=None
    for Y in product(G,repeat=P.N):
        s,b=P.evaluate(Y)
        if b>B:continue
        a=s if charge else raw(P,Y)
        if z is None or a>z:z,ans,bits=a,Y,b
    assert z is not None
    return z
def trees():
    R=Random(92);S=Counter()
    for rep in range(95):
        H=R.randrange(1,4);Q=tuple(tuple(range(R.randrange(2,4)))for _ in range(H));N=1
        while prod(map(len,Q))**(N+1)<=8192 and N<5 and R.randrange(6):N+=1
        parents=[-1]+[R.randrange(v)for v in range(1,N)]
        C=[0]+[8*R.randrange(1,5)for v in range(1,N)]
        U=[{h:tuple(factor(R.randrange(73))for q in Q[h])for h in range(H)if R.randrange(5)}for _ in range(N)]
        P=Problem(parents,Q,U,C);active=P.active;single=tuple((h,)for h in active);joint=(active,)if active else ()
        # Resource cap spans any integer-bit quantity including non-byte multiples;
        # actual wire candidates still sum whole bytes.
        B=R.randrange(1+sum(cost(C[v],H)for v in range(1,N)))
        for charge in (True,False):
            opt=brute(P,B,charge)
            A=solve_budget(P,B,max(1,P.cells(joint)),1,partition=joint,charge=charge)
            assert A['certified'] and A['lower']==opt
            z=solve_budget(P,B,max(1,P.cells(single)),1,partition=single,charge=charge)
            assert z['lower']<=opt<=z['upper'] and z['wire_bits']<=B
            if not z['certified']:S['honest_capped']+=1
            z=solve_budget(P,B,max(1,P.cells(single)),2**N,partition=single,charge=charge)
            assert z['certified'] and z['lower']==opt
            assert z['wire_bits']<=B and priced(raw(P,z['labels']),z['wire_bits'],charge)==opt
            S['exact_cap_trees']+=1;S['relaxations']+=z['ledger']['relaxations']
            S['infeasible_relaxed_witnesses']+=z['ledger'].get('relaxation_infeasible_true_witness',0)
    return dict(S)
def unsupported():
    # actual C=16 (one-byte context plus descriptor), two heads, root fixed.
    # one change cost32, both56, raw log gain40/head. Budget32 makes the
    # unsupported single-change point uniquely optimal in likelihood value.
    P=Problem([-1,0],((0,1),(0,1)),[
        {0:(F(1),F(0)),1:(F(1),F(0))},
        {0:(factor(40),F(1)),1:(factor(40),F(1))}
    ],[0,16])
    A=((0,),(1,))
    z=P.solve(P.cells(A),8,partition=A)
    assert z['certified'] and z['wire_bits']==56 and z['lower']==factor(56)
    y=solve_budget(P,32,P.cells(A),8,partition=A)
    assert y['certified'] and y['wire_bits']==32 and y['lower']==factor(72)
    t=solve_budget(P,28,P.cells(A),1,partition=A)
    assert not t['certified'] and t['ledger']['relaxation_infeasible_true_witness']==1
    u=solve_budget(P,28,P.cells(A),8,partition=A)
    assert u['certified'] and u['wire_bits']==0 and u['lower']==factor(80)
    # For any nonnegative multiplier λ: if one beats absent -> λ<=40/32;
    # then both strictly beats one (40-24λ>0). This rational identity is exact.
    assert 40-24*F(40,32)>0
    return dict(unconstrained_bits=56,hard32_bits=32,hard28_bits=0,hard28_branch_batches=u['ledger']['relaxations'],
                unsupported_pareto=True,infeasible_relaxed_witness_ignored=True)
def run():
    return dict(transform_states=transforms(),random=trees(),unsupported=unsupported())
if __name__=='__main__':print(json.dumps(run(),sort_keys=True))
