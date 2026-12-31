"""Exact population identifiability of typed neutral overwrite
effects from raw readout mixtures. No latent labels/outcome data.
Declared observed neutral exposure contexts, actual write program
types and distinct identifiable native channels are prerequisites.
"""
from fractions import Fraction as F
from dataclasses import dataclass
from collections import defaultdict,deque

@dataclass(frozen=True)
class Exposure:
    types:tuple
    reader:int
    weights:tuple # actual observable coefficients for each distinct write value
    def __post_init__(self):
        T=tuple(self.types);A=tuple(map(F,self.weights))
        if not T or len(A)!=len(T)or any(type(x)!=int or x<0 for x in T+(self.reader,))or any(a<=0 for a in A)or sum(A)>=1:raise ValueError("interior separated weights")
        object.__setattr__(self,'types',T);object.__setattr__(self,'weights',A)

def deterministic_weights(B,P):
    """Actual distinct native word cylinder partition + outside atom.
    Every complete native word is prefix-free under terminal delimiter;
    B[-1]>0 is genuine positive literal reserve outside finite bank.
    Population probabilities, not observed gold/latent write index.
    """
    B=tuple(map(F,B));P=tuple(map(F,P))
    if len(B)!=len(P)or len(B)<2 or any(x<0 for x in B+P)or sum(B)!=1 or sum(P)!=1 or not B[-1]>0:raise ValueError("known raw partition")
    c=P[-1]/B[-1];A=tuple(y-c*x for x,y in zip(B[:-1],P[:-1]))
    if not 0<c<=1 or any(v<0 for v in A)or c+sum(A)!=1:raise ValueError("no proper literal/native mixture")
    return A
def predicted(T,r,q,b):
    a=b[r];R=[]
    for t in reversed(T):
        R.append(a*q[t]);a*=1-q[t]
    return tuple(reversed(R))

@dataclass(frozen=True)
class Component:
    ids:tuple
    slope:tuple
    offset:tuple
    lower:F|None
    upper:F|None
    fixed:F|None
    def admissible(self,z):
        return (self.lower is None or z>self.lower)and(self.upper is None or z<self.upper)
    def choose(self,other=False):
        if self.fixed is not None:return self.fixed
        l,h=self.lower,self.upper
        if l is None and h is None:return F(int(other))
        if l is None:return h-(2 if other else 1)
        if h is None:return l+(2 if other else 1)
        return (2*l+h)/3 if other else (l+h)/2
    def values(self,other=False):
        z=self.choose(other)
        if not self.admissible(z):raise RuntimeError("positive affine solution")
        return dict(zip(self.ids,(a*z+b for a,b in zip(self.slope,self.offset))))

class Incompatible(ValueError):pass
class Solver:
    """Positive affine graph, O(V+E) exact rational arithmetic.
    No dense global elimination or latent-world parameter sweep.
    Variable IDs 0..nw−1 are reciprocal write gates x>1, remaining
    are read mixture strengths beta in (0,1). Ties are explicit
    actual offered code-sharing hypotheses, not hidden ground-truth
    operation identities.
    """
    def __init__(self,nw,nr,exposures,ties=()):
        if type(nw)!=int or type(nr)!=int or nw<0 or nr<0:raise ValueError("finite type counts")
        self.nw=nw;self.nr=nr;self.E=tuple(exposures);self.G=[[]for _ in range(nw+nr)];self.edges=[]
        def edge(u,v,a,b,label):
            if not 0<=u<nw+nr or not 0<=v<nw+nr or a<=0:raise ValueError("affine equation")
            j=len(self.edges);self.edges.append((u,v,a,b,label))
            self.G[u].append((v,a,b,j));self.G[v].append((u,1/a,-b/a,j))
        for s,e in enumerate(self.E):
            if e.reader>=nr or any(t>=nw for t in e.types):raise ValueError("actual type reference")
            for i,(u,v)in enumerate(zip(e.types,e.types[1:])):
                edge(u,v,e.weights[i]/e.weights[i+1],F(1),(s,i))
            edge(e.types[-1],nw+e.reader,e.weights[-1],F(0),(s,'terminal'))
        for i,(u,v)in enumerate(ties):
            if not 0<=u<nw+nr or not 0<=v<nw+nr or (u<nw)!=(v<nw):raise ValueError("same-kind physical parameter sharing")
            edge(u,v,F(1),F(0),('tie',i))
        self.C=[];at={}
        for r in range(nw+nr):
            if r in at:continue
            A={r:(F(1),F(0))};Q=deque((r,));z=None;source=None
            while Q:
                u=Q.popleft();a,b=A[u]
                for v,c,d,j in self.G[u]:
                    p,q=c*a,c*b+d
                    if v not in A:A[v]=(p,q);Q.append(v);continue
                    x,y=A[v];slope=x-p;offset=q-y
                    if not slope:
                        if offset:raise Incompatible(("affine cycle inconsistency",self.edges[j],x,y,p,q))
                        continue
                    w=offset/slope
                    if z is not None and z!=w:raise Incompatible(("conflicting fixed scale",self.edges[source],self.edges[j],z,w))
                    z=w;source=j
            lo=hi=None
            for u,(a,b)in A.items():
                if a<=0:raise RuntimeError("positive affine slope")
                l=(1-b)/a if u<nw else -b/a
                lo=l if lo is None else max(lo,l)
                if u>=nw:
                    h=(1-b)/a;hi=h if hi is None else min(hi,h)
            if lo is not None and hi is not None and lo>=hi:raise Incompatible(("empty interior component",tuple(A),lo,hi))
            X=tuple(sorted(A));C=Component(X,tuple(A[u][0]for u in X),tuple(A[u][1]for u in X),lo,hi,z)
            if z is not None and not C.admissible(z):raise Incompatible(("fixed scale outside interior",X,z,lo,hi))
            for u in X:at[u]=len(self.C)
            self.C.append(C)
        self.at=at
        self.verify(*self.witness())
    @property
    def identified(self):return all(c.fixed is not None for c in self.C)
    @property
    def free_dimension(self):return sum(c.fixed is None for c in self.C)
    def witness(self,alternate_component=None):
        if alternate_component is not None and not 0<=alternate_component<len(self.C):raise ValueError("component")
        V={}
        for i,C in enumerate(self.C):V.update(C.values(i==alternate_component))
        q=tuple(1/V[i]for i in range(self.nw));b=tuple(V[self.nw+i]for i in range(self.nr))
        return q,b
    def verify(self,q,b):
        if len(q)!=self.nw or len(b)!=self.nr or any(not 0<x<1 for x in q+b):raise ValueError("interior parameters")
        V=tuple(1/x for x in q)+tuple(b)
        if any(V[v]!=a*V[u]+c for u,v,a,c,label in self.edges):raise RuntimeError("affine equations")
        if any(predicted(e.types,e.reader,q,b)!=e.weights for e in self.E):raise RuntimeError("observable mixture")
        return True
    def report(self):
        q,b=self.witness()
        return dict(write_types=self.nw,read_types=self.nr,exact_equations=len(self.edges),components=len(self.C),free_dimension=self.free_dimension,identified=self.identified,
            witness_gates=tuple(map(str,q)),witness_read_strengths=tuple(map(str,b)),witness_read_odds=tuple(str(x/(1-x))for x in b))

def interval_constraints(nw,nr,exposures):
    """Exact necessary linear constraints for independent confidence
    intervals on observable weights. Tuple rows (a,b) encode a·z<=b.
    This is a RELAXATION (ratios of intervals may share weights),
    not sufficient for joint feasible original nonlinear observations.
    Caller can use exact rational LP/physical candidate checks.
    Natural open domains x>1, beta∈(0,1) imposed separately.
    """
    R=[]
    def row(C,b):
        D=defaultdict(F)
        for i,a in C:D[i]+=F(a)
        R.append((tuple(sorted((i,a)for i,a in D.items()if a)),F(b)))
    for T,r,I in exposures:
        T=tuple(T);I=tuple((F(l),F(h))for l,h in I)
        if len(T)!=len(I)or not T or any(type(x)!=int or not 0<=x<nw for x in T)or type(r)!=int or not 0<=r<nr or any(not 0<=l<=h<=1 for l,h in I):raise ValueError("observable interval contract")
        if any(h==0 for l,h in I):raise Incompatible("interior write weight cannot be identically zero")
        for u,v,(a,b),(c,d)in zip(T,T[1:],I,I[1:]):
            row(((u,a/d),(v,-1)),-1)
            if c>0:row(((v,1),(u,-b/c)),1)
        a,b=I[-1];u=T[-1];v=nw+r
        row(((u,a),(v,-1)),0);row(((v,1),(u,-b)),0)
    return tuple(R)

