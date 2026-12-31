"""Weighted positive latent operation chart. Source-only independent reference.
A tied pair (a,b) has dyadic viability 2**e[a,b] and proper output row.
Sum every binary tree and every same-length shortest-path word before root
normalization. This learns derivation selection as well as output semantics.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter,defaultdict
from functools import lru_cache
from math import comb
from time import perf_counter
from binary_composition_learning import Model,decode,uv,readuv,normalize,reduced
from integer_composition_chart import IntegerRules

@dataclass
class Weighted:
    model: Model
    exponents: dict
    def wire(self):
        old=self.model.wire();C=len(self.model.symbols)
        z=b'WCA1'+uv(len(old))+old+uv(len(self.exponents))
        for (a,b),e in sorted(self.exponents.items()):
            if not(0<=a<C and 0<=b<C and isinstance(e,int) and e):raise ValueError("canonical sparse exponent")
            z+=uv(a*C+b)+uv(2*e if e>=0 else -2*e-1)
        return z
    @classmethod
    def read(cls,z):
        if z[:4]!=b'WCA1':raise ValueError("magic")
        n,p=readuv(z,4);M=decode(z[p:p+n]);p+=n;C=len(M.symbols);n,p=readuv(z,p);E={}
        for _ in range(n):
            x,p=readuv(z,p);v,p=readuv(z,p);e=v//2 if not v%2 else -(v+1)//2
            k=divmod(x,C)
            if x>=C*C or not e or k in E:raise ValueError("exponent")
            E[k]=e
        W=cls(M,E)
        if p!=len(z) or W.wire()!=z:raise ValueError("wire")
        return W

def canonical_weight(W):
    """Least actual wire fee among global integer shifts; no data consulted.
    Between zero and signed-ULEB boundaries code size is constant. Across
    monotone tails outside the extrema a shift toward zero cannot cost more.
    """
    C=len(W.model.symbols);E={(a,b):W.exponents.get((a,b),0)for a in range(C)for b in range(C)}
    lo=-max(E.values());hi=-min(E.values());R={lo,hi}
    lim=hi-lo
    thresholds=[];k=64
    while k<=lim:
        thresholds.extend((k,-k,-k-1));k*=128
    thresholds.extend((0,))
    for e in set(E.values()):
        for x in thresholds:
            for q in (x-e-1,x-e,x-e+1):
                if lo<=q<=hi:R.add(q)
    def shift(q):
        return Weighted(W.model,{p:e+q for p,e in E.items()if e+q})
    return min((shift(q)for q in R),key=lambda X:(len(X.wire()),X.wire()))


class WeightedRules:
    def __init__(self,W):
        M=W.model;R=IntegerRules(M);C=self.C=R.C;self.B=R.B;self.d=R.d
        self.lo=min(0,*W.exponents.values()) if W.exponents else 0
        self.s0=1<<(-self.lo);self.Q=R.Q*self.s0
        # Aggregate untouched terms in default units; every overridden pair
        # removed from this default exactly once, then added in actual units.
        self.G=R.G;self.rows=[]
        for a,b in sorted(set(M.rows)|set(W.exponents)):
            sigma=1<<(W.exponents.get((a,b),0)-self.lo)
            row=M.rows.get((a,b))
            if row is None:self.rows.append((a,b,sigma,None))
            elif row[0]==0:
                _,k,(y,t)=row;g=(R.G>>k)*t
                self.rows.append((a,b,sigma,(0,y,g)))
            else:
                q=tuple(int(R.Q*x)*sigma for x in M.law(a,b))
                assert sum(q)==R.Q*sigma
                self.rows.append((a,b,sigma,(1,q)))
    def add_product(self,Z,A,B):
        # Separate default untouched mass from nonnegative actual base
        # and spike terms. Complexity O(C+sparse+C*dense), rather than
        # O(C*all rows). No subtraction from actual outcome masses.
        untouched=sum(A)*sum(B);base=0
        for a,b,sigma,T in self.rows:
            w=A[a]*B[b];untouched-=w
            if not w:continue
            if T is None:base+=w*sigma*self.G
            elif T[0]==0:
                _,y,g=T;base+=w*sigma*(self.G-g);Z[y]+=w*sigma*g*self.d
            else:
                for j,q in enumerate(T[1]):Z[j]+=w*q
        assert untouched>=0
        base+=untouched*self.s0*self.G
        for j,q in enumerate(self.B):Z[j]+=base*q
    def law(self,e,s,t,work_cap=None):
        from binary_composition_learning import layer_dag
        L,E,V=layer_dag(e,s,t);C=self.C
        if L is None or L==0:return None,dict(route="no nonempty path",depth=L,work=0)
        D=defaultdict(lambda:[0]*C);ops=0
        for u,v,a in E:
            z=D[u,v]
            if 0<=a<C:z[a]+=self.d
            else:
                for j,b in enumerate(self.B):z[j]+=b
        cost=C+sum(1 if x[3] is None or x[3][0]==0 else C for x in self.rows)
        for k in range(2,L+1):
            for i in range(L-k+1):
                j=i+k
                for m in range(i+1,j):
                    for u in V[i]:
                        for v in V[j]:
                            for w in V[m]:
                                A=D.get((u,w));B=D.get((w,v))
                                if A is None or B is None:continue
                                if work_cap is not None and ops+cost>work_cap:
                                    return None,dict(route="unresolved resource",depth=L,work=ops)
                                self.add_product(D[u,v],A,B);ops+=cost
        return normalize(D[s,t]),dict(route="exact weighted layered DAG",depth=L,work=ops,max_integer_bits=max(sum(z).bit_length()for z in D.values()))
    def word(self,w):
        C=self.C;n=len(w)
        if not n:raise ValueError("nonempty word")
        T={}
        for j,a in enumerate(w):
            T[j,j+1]=[self.d*int(a==b)for b in range(C)] if 0<=a<C else list(self.B)
        for k in range(2,n+1):
            for i in range(n-k+1):
                j=i+k;z=[0]*C
                for m in range(i+1,j):self.add_product(z,T[i,m],T[m,j])
                T[i,j]=z
        return tuple(T[0,n])
    def laws(self,D,deadline=float("inf")):
        # Every n-leaf derivation common factor d**n*(Q0*2**-lo)**(n-1).
        # The same-length contract is essential; variable lengths need
        # rational rescaling and a declared prior over lengths.
        P={};R={}
        for w in sorted({w for d in D for w,n in d}):
            if perf_counter()>=deadline:return None
            P[w]=self.word(w)
        for d in D:
            if not d or len({len(w)for w,n in d})!=1 or any(n<=0 for w,n in d):raise ValueError("same-length path descriptor")
            V=[0]*self.C
            for w,n in d:
                for y,k in enumerate(P[w]):V[y]+=n*k
            R[d]=normalize(V)
        return R

def slow(W,w):
    """Independent rational recursion (no integer scaling, no default factor)."""
    M=W.model;C=len(M.symbols)
    @lru_cache(None)
    def r(i,j):
        if j==i+1:
            x=w[i];return tuple(F(int(x==a))for a in range(C))if 0<=x<C else M.base
        z=[F(0)]*C
        for k in range(i+1,j):
            A,B=r(i,k),r(k,j)
            for a in range(C):
                for b in range(C):
                    g=F(2)**W.exponents.get((a,b),0);m=A[a]*B[b]*g
                    for c,q in enumerate(M.law(a,b)):z[c]+=m*q
        return tuple(z)
    return r(0,len(w))

def control():
    from random import Random
    from grouped_composition_learner import exact_laws
    r=Random(43);checks=0;unweighted=0;gauge=0
    for C in (2,3,4):
        S=tuple(bytes([j])for j in range(C));M=Model(S,normalize(tuple(range(1,C+1))),{(0,1):(0,3,(0,3)),(1,0):(0,2,(1,1))})
        for n in range(1,6):
            D={tuple((tuple(r.randrange(-1,C)for _ in range(n)),r.randrange(1,4))for _ in range(3)):tuple([1]*C)for _ in range(3)}
            W=Weighted(M,{(0,1):2,(1,0):-2});assert Weighted.read(W.wire()).wire()==W.wire()
            A=WeightedRules(W).laws(D)
            for d in D:
                V=[F(0)]*C
                for w,k in d:
                    for y,q in enumerate(slow(W,w)):V[y]+=k*q
                assert A[d]==normalize(V);checks+=1
            X=WeightedRules(Weighted(M,{})).laws(D);Y,_=exact_laws(M,D)
            assert X==Y;unweighted+=len(D)
            # Global scale gauge for equal leaf count.
            E={(a,b):W.exponents.get((a,b),0)+1 for a in range(C) for b in range(C)}
            E={p:e for p,e in E.items()if e};assert A==WeightedRules(Weighted(M,E)).laws(D);gauge+=len(D)
    print(dict(status='PASS',exact_fraction=checks,uniform_reduction=unweighted,global_scale_gauge=gauge))
if __name__=='__main__':control()
