"""Exact small controls for observational ambiguity cost / fractional cover.
No data and no claimed efficient LP implementation."""
from fractions import Fraction as F
from itertools import combinations,permutations
from random import Random
from math import inf

def linear(A,b):
    n=len(b);M=[list(map(F,r))+[F(v)] for r,v in zip(A,b)]
    for j in range(n):
        i=next((i for i in range(j,n) if M[i][j]),None)
        if i is None:return None
        M[j],M[i]=M[i],M[j];v=M[j][j];M[j]=[x/v for x in M[j]]
        for i in range(n):
            if i!=j and M[i][j]:
                v=M[i][j];M[i]=[x-v*y for x,y in zip(M[i],M[j])]
    return tuple(r[-1] for r in M)

def vertex_opt(rows,n,objective,up):
    # rows (a,b) denote a*x>=b; exact enumeration only tiny controls.
    def dot(x,y):return sum(a*b for a,b in zip(x,y))
    ans=None
    for S in combinations(rows,n):
        x=linear([a for a,b in S],[b for a,b in S])
        if x is None or any(dot(a,x)<b for a,b in rows):continue
        z=dot(objective,x)
        if ans is None or (z>ans[0] if up else z<ans[0]):ans=z,x
    return ans

def certify(A,c):
    # A[a] set of possible worlds for which candidate a is correct.
    m=len(c);n=1+max(set().union(*A));assert set().union(*A)==set(range(n))
    E=lambda n,j:tuple(int(k==j) for k in range(n))
    incidence=[tuple(int(t in s) for s in A) for t in range(n)]
    primal=vertex_opt([(r,1) for r in incidence]+[(E(m,j),0) for j in range(m)],m,c,False)
    dual=vertex_opt([(tuple(-int(t in s) for t in range(n)),-c[j]) for j,s in enumerate(A)]+[(E(n,j),0) for j in range(n)],n,[1]*n,True)
    v,w=primal;u,z=dual;assert v==u and v>0
    q=tuple(x/sum(w) for x in w);mu=sum(x*y for x,y in zip(q,c))
    p=tuple(sum(q[j] for j,s in enumerate(A) if t in s) for t in range(n))
    assert max(mu/x for x in p)==v
    hard=None;checks=0
    for order in permutations(range(m)):
        C=[None]*n;t=F(0)
        for j in order:
            t+=c[j]
            for i in A[j]:
                if C[i] is None:C[i]=t
        assert all(x is not None for x in C)
        assert sum(a*b for a,b in zip(C,z))/v>=v/2;checks+=1
        v0=max(C);hard=v0 if hard is None else min(hard,v0)
    integral=min(sum(c[j] for j in S) for k in range(1,m+1) for S in combinations(range(m),k) if set().union(*(A[j] for j in S))==set(range(n)))
    assert hard==integral
    return v,checks

def controls():
    R=Random(20261231);count=checks=0
    for _ in range(48):
        n=R.randrange(1,5);m=R.randrange(1,5)
        A=[{i for i in range(n) if R.randrange(2)} for j in range(m)]
        for i in set(range(n))-set().union(*A):A[R.randrange(m)].add(i)
        c=[F(R.randrange(1,8),R.randrange(1,4)) for _ in range(m)]
        v,k=certify(A,c);count+=1;checks+=k
    # Overlapping answers: fractional cover 3/2.
    v,k=certify([{0,1},{1,2},{0,2}],[F(1)]*3);assert v==F(3,2)
    count+=1;checks+=k
    # Singleton equal-cost sharp asymptotic comparison.
    for n in range(1,8):
        v,k=certify([{i} for i in range(n)],[F(1)]*n)
        assert v==n and sum(range(1,n+1))/F(n)==F(n+1,2)
        count+=1;checks+=k
    return {'exact_cover_primal_dual_controls':count,'all_permutation_dual_cost_checks':checks}
if __name__=='__main__':print(controls())