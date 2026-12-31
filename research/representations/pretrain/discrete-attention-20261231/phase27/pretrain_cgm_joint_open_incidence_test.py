from cgm_groups import *
from cgm_incidence import Incidence,group,best
from random import Random
import json

def groups():
    R=Random(4);n=zero=0
    for _ in range(240):
        C=8*R.randrange(1,5);d=R.randrange(0,9);k=R.randrange(5)
        I={h:tuple(None if v==0 else F(v-1,7)for v in (R.randrange(1,10),R.randrange(10)))for h in range(d)}
        l=Counter();A=group(C,I,k,l)
        Z=[]
        for z in product((0,1),repeat=d):
            q=[I[h][z[h]]for h in range(d)]
            if any(v is None for v in q):continue
            Z.append((prod(q)*factor(cost(C,k+sum(z))),tuple(enumerate(z))))
        B=best(Z);assert (A is None)==(B is None)
        if A is not None:
            assert A[0]==B[0]
            z=dict(A[1]);assert set(z)==set(I)
            assert prod(I[h][z[h]]for h in I)*factor(cost(C,k+sum(z.values())))==A[0]
        n+=1;zero+=int('zero_group_count_cells'in l)
    return n,zero

def brute(P,inc,fixed):
    G=list(product(*(range(q)for q in P.sizes)));z=None
    for Y in product(G,repeat=P.N):
        def change(h,v):return int(Y[v][h]!=Y[P.parents[v]][h])
        if any(change(h,v)!=k for (h,v),k in fixed.items()):continue
        def rc(v,a,b):return cost(P.C[v],sum(x!=y for x,y in zip(a,b))-sum(
                change(h,v)for h in inc.var[v]if (h,v)in inc.cutset and (h,v)not in fixed))
        s=P.evaluate(Y,rc)[0]
        if z is None or s>z:z=s
    return z
def trees():
    R=Random(19);S=Counter()
    for k in range(100):
        H=R.randrange(1,4);Q=tuple(tuple(range(R.randrange(1,4)))for _ in range(H))
        N=1
        while prod(map(len,Q))**(N+1)<=4096 and N<5 and R.randrange(5):N+=1
        par=[-1]+[R.randrange(v)for v in range(1,N)]
        C=[0]+[8*R.randrange(1,6)for v in range(1,N)]
        U=[{h:tuple(F(0)if R.randrange(11)==0 else factor(R.randrange(70))for q in Q[h])for h in range(H)if R.randrange(4)}for v in range(N)]
        P=Problem(par,Q,U,C);I=Incidence(P)
        fixed={e:R.randrange(2)for e in I.cut if R.randrange(3)==0}
        a=I.relaxed(fixed)
        b=brute(P,I,fixed)
        assert (a[2] is None)==(b is None)
        if b is not None:assert a[0]==b
        # Independent true objective, no relaxed omissions, ordinary enumeration.
        G=list(product(*(range(q)for q in P.sizes)))
        opt=max(P.evaluate(Y)[0]for Y in product(G,repeat=N))
        z=I.solve(1)
        assert z['lower']<=opt<=z['upper']
        if z['upper']!=z['lower']:S['honest_gaps']+=1
        y=I.solve((1<<(len(I.cut)+1))-1)
        assert y['lower']==y['upper']==opt and y['certified']
        S['exact_trees']+=1;S['cut_rank_sum']+=len(I.cut);S['relaxations']+=y['ledger']['relaxations'];S['acyclic']+=int(not I.cut)
        if not I.cut:assert y['ledger']['relaxations']==1
    return dict(S)
def chain():
    H=12;Q=((64,128,192),)*H;N=H
    R=Random(6);U=[{h:tuple(factor(R.randrange(30))for _ in Q[h])for h in range(H)}]
    for i in range(H-1):
        U.append({h:tuple(factor(R.randrange(70))for _ in Q[h])for h in (i,i+1)})
    P=Problem([-1]+[0]*(N-1),Q,U,[0]+[16]*(N-1));I=Incidence(P);assert not I.cut
    a=I.solve(1);assert a['certified']
    # Independent chain factorization among root head labels, directly enumerate
    # each leaf's two desired labels and use one-dimensional chain DP.
    V=list(U[0][0])
    for i in range(H-1):
        W=U[i+1];T=[]
        for y in range(3):
            z=F(0)
            for x in range(3):
                w=max(W[i][a]*W[i+1][b]*factor(cost(16,int(a!=x)+int(b!=y)))for a in range(3)for b in range(3))
                z=max(z,V[x]*w*U[0][i+1][y])
            T.append(z)
        V=T
    assert max(V)==a['lower']
    return dict(heads=H,full_vector_cells=P.cells((P.active,)),cycle_rank=0,forest_batches=1,ledger=a['ledger'])
def triangle():
    U=[{}]
    for a,b in ((0,1),(1,2),(0,2)):
        for z in (0,1):U.append({a:tuple(F(q==z)for q in (0,1)),b:tuple(F(q!=z)for q in (0,1))})
    P=Problem([-1]+[0]*6,((0,1),)*3,U,[0]+[16]*6);I=Incidence(P)
    assert len(I.cut)==4
    z=I.solve(31);assert z['lower']==factor(176) and z['certified']
    return dict(cycle_rank=4,relaxations=z['ledger']['relaxations'],wire_bits=z['wire_bits'])
def run():
    n,z=groups()
    return dict(group_checks=n,zero_group_DP=z,random_trees=trees(),chain=chain(),triangle=triangle())
if __name__=='__main__':print(json.dumps(run(),sort_keys=True))
