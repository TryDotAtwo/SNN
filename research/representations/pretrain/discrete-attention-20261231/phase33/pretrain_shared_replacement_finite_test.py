"""Finite arbitrary substitution semiring controls, exact no corpus."""
from fractions import Fraction as F
from random import Random
from itertools import product
from collections import Counter
from shared_rat_graph import Factor
from shared_rat_finite import *
import json,time

def literal(g,j):
    A=g.g;Z=F(0);V=tuple(A.dom)
    for x in product(*(A.dom[v]for v in V)):
        a=dict(zip(V,x));w=F(1)
        for f in A.factors:w*=f.values[tuple(a[v]for v in f.scope)][j]
        Z+=w
    return Z
def arbitrary_graph(R,D,domains):
    V=list(domains);A=[]
    for _ in range(R.randrange(1,5)):
        S=tuple(R.sample(V,R.randrange(1,min(3,len(V))+1)));r=S[-1]
        T={}
        for a in product(*(domains[v]for v in S[:-1])):
            rows=[[]for y in domains[r]]
            for j in range(D):
                w=[R.randrange(0,4)for y in domains[r]]
                if not any(w):w[0]=1
                for k,x in enumerate(w):rows[k].append(F(x,sum(w)))
            for y,rowvec in zip(domains[S[-1]],rows):T[a+(y,)]=tuple(rowvec)
        A.append(Factor(S,T))
    return A
def random_controls():
    R=Random(632);L=Counter()
    for _ in range(70):
        D=R.randrange(2,18);domains={j:tuple(range(R.randrange(2,4)))for j in range(R.randrange(1,4))}
        P=arbitrary_graph(R,D,domains);G=FiniteGraph(domains,P,D)
        E=dict(domains);v=R.choice(list(E));E[v]=(R.choice(E[v]),);H=FiniteGraph(E,P,D)
        C=[(j,R.randrange(0,7))for j in range(D)]
        I=[j for j,b in C if (j+b)%3]
        if not I:continue
        Q=[(H,2),(G,-2)]
        for g in (G,H):
            V,M=g.all(range(D))
            for j,z in enumerate(V):
                assert g.scalar(j)[0]==literal(g,j)==z
                L['arbitrary_finite_marginals']+=1
            L['partition_value_ops']+=M.get('partition_value_ops',0)
            L['dense_value_ops']+=M.get('dense_value_ops',0)
        T=[]
        for j in I:
            z=literal(G,j);a=literal(H,j)
            if z:T.append((F(2)**-C[j][1]*(a/z)**2,j))
        z,w,A=select_finite(Q,C,lambda j,b:(j+b)%3!=0)
        v,u,B=select_finite(Q,C,lambda j,b:(j+b)%3!=0,True)
        if T:
            e=max(z for z,j in T);assert z.fraction()==v.fraction()==e
        else:assert z is None and v is None
        L['exact_priced_arbitrary_grid_optima']+=1
        L['invalid_partition_candidates']+=A.get('invalid_partition_candidates',0)
    return dict(L)
def dense_and_support_control():
    D=33;domain={'a':(0,1)}
    # Every candidate's first conditional different; deliberately changes
    # exact support at endpoints, a nonpolynomial finite replacement family.
    V=tuple(F(j,D-1)for j in range(D))
    G=FiniteGraph(domain,(Factor(('a',),{(0,):V,(1,):tuple(1-x for x in V)}),),D)
    H=FiniteGraph({'a':(0,)},(Factor(('a',),{(0,):V,(1,):tuple(1-x for x in V)}),),D)
    C=[(j,j%5)for j in range(D)]
    x,w,A=select_finite([(H,1),(G,-1)],C)
    assert x.fraction()==max(V[j]*F(2)**-b for j,b in C)
    assert A['dense_value_ops']>=D
    # Arbitrary candidate with zero full partition excluded. Other output
    # can also be zero for valid partition, and must remain a zero score.
    K=FiniteGraph({'a':(0,)},(Factor(('a',),{(0,):tuple(F(j!=3)for j in range(D))}),),D)
    z,w,L=select_finite([(H,1),(K,-1)],C)
    assert z.fraction()==max(V[j]*F(2)**-b for j,b in C if j!=3)
    assert L['invalid_partition_candidates']==1
    return {'dense_grid':D,'dense_value_ops':A['dense_value_ops'],'zero_partition_excluded':1}
def compressed_chain():
    D=256;n=7;dom={k:(0,1)for k in range(n)}
    def vec(f):return tuple(f(j%4)for j in range(D))
    A=[Factor((0,),{(i,):vec(lambda g:F(1,2))for i in (0,1)})]
    for k in range(1,n):
        B={}
        for i,j in product((0,1),repeat=2):
            B[i,j]=vec(lambda g:F(g+1,5)if i==j else F(4-g,5))
        A.append(Factor((k-1,k),B))
    for k in range(n):
        A.append(Factor((k,),{(i,):vec(lambda g:F((g+1)if i==k%2 else(4-g),5))for i in (0,1)}))
    G=FiniteGraph(dom,A,D);C=[(j,(j*17)%11)for j in range(D)]
    t=time.perf_counter();z,w,L=select_finite([(G,1)],C);v1=time.perf_counter()-t
    t=time.perf_counter();a,b,M=select_finite([(G,1)],C,force_scalar=True);v2=time.perf_counter()-t
    assert z==a and L['objective_classes']<=4
    # Independent literal check of each distinct source regime exactly once.
    vals=[literal(G,j)for j in range(4)]
    assert z.fraction()==max(vals[j%4]*F(2)**-b for j,b in C)
    return {'grid':D,'states':n,'partition':L,'scalar':M,
            'cpu_seconds_partition':v1,'cpu_seconds_scalar':v2,
            'scope':'single manufactured finite graph, common source tables/schedule excluded'}
def run():return {'arbitrary':random_controls(),'dense_support':dense_and_support_control(),'compressed_chain':compressed_chain()}
if __name__=='__main__':print(json.dumps(run(),sort_keys=True))
