"""Learnable finite shared random transformation of a causal bundle.

Actual row marginals are fixed by arbitrary installed finite Scan
operators. Persistent coupling is a NEW proper repeated-use semantics,
not equivalent to fresh Scan calls. No new CP tag; materialize as
existing categorical Operation/Bank, and score complete model.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
from itertools import combinations
from bisect import bisect_right
from math import gcd
from broad_categorical_roles import Operation
from persistent_broad_roles import Bank
from predictive_state_operations import Refused
from causal_observable_moments import total

def check_extent(A):
    A=tuple(A)
    if not A or any(type(x)is not int or x<1 for x in A):raise ValueError("actual finite operation carrier")
    return A

def ranges(D):
    i=0;R=[]
    for n in D:R.append((i,i+n));i+=n
    return tuple(R)

def identity(D):return tuple(a for d in D for a in range(d))
def check_map(D,g):
    g=tuple(g)
    if len(g)!=sum(D)or any(type(x)is not int or not 0<=x<d for d,(i,j)in zip(D,ranges(D))for x in g[i:j]):raise ValueError("actual typed deterministic transformation")
    return g

def compose(D,a,b):
    """Chronological a then b: each block acts on own carrier."""
    return tuple(b[i+a[k]]for i,j in ranges(D)for k in range(i,j))

def tickets(p,L):
    p=tuple(map(L.checked,p));d=1
    if not p or min(p)<0 or total(p,L)!=1:raise ValueError("actual proper map probability row")
    for x in p:
        d=int(L.mul(d//gcd(d,x.denominator),x.denominator))
    return tuple(int(L.mul(x,d))for x in p)

@dataclass(frozen=True)
class Lift:
    dims:tuple
    mass:tuple # (flat tuple of maps, positive rational probability)
    def __post_init__(self):
        D=check_extent(self.dims);A0=tuple(self.mass)
        if any(isinstance(w,bool)or not isinstance(w,(int,F))for g,w in A0):raise ValueError("actual rational coupling weight")
        A=tuple((check_map(D,g),F(w))for g,w in A0)
        if not A or any(w<=0 for _,w in A)or len({g for g,w in A})!=len(A)or sum((w for g,w in A),F(0))!=1:raise ValueError("actual rational map coupling")
        object.__setattr__(self,"dims",D);object.__setattr__(self,"mass",tuple(sorted(A)))
    def marginal(self,L):
        M=[[F(0)]*d for d in self.dims for _ in range(d)]
        for g,w in self.mass:
            for i,x in enumerate(g):M[i][x]=L.add(M[i][x],w);L.work(1,sum(d*d for d in self.dims),"actual map row marginal")
        return tuple(tuple(r)for r in M)
    @classmethod
    def quantile(cls,dims,rows,L,cap):
        """Shared interval breakpoints: support <=1+sum d(d-1).
        Arbitrary finite rational row coupling offer, not optimal
        dependence/CP. The caller may learn all other couplings."""
        D=check_extent(dims);S=tuple(d for d in D for _ in range(d))
        if type(cap)is not int or cap<1 or 3*sum(S)+len(S)>cap:raise Refused("actual initial scan row and interval payload")
        rows=tuple(tuple(map(L.checked,r))for r in rows)
        if len(rows)!=len(S)or any(len(r)!=n or min(r)<0 or total(r,L)!=1 for r,n in zip(rows,S)):raise ValueError("actual proper installed scan rows")
        B={F(0),F(1)};C=[]
        for r in rows:
            a=F(0);z=[]
            for x in r:a=L.add(a,x);z.append(a)
            B.update(z);C.append(tuple(z))
            L.work(len(r),len(B)+sum(map(len,C)),"actual common quantile map breakpoints")
        B=sorted(B);n=len(B)-1
        if n*len(S)+sum(S)+len(B)>cap:raise Refused("actual quantile map payload")
        A=[]
        for a,b in zip(B,B[1:]):
            g=tuple(bisect_right(z,a)for z in C);A.append((g,L.add(b,-a)));L.work(len(g),n*len(g),"actual rational shared random function")
        # Different intervals have distinct maps because at least one
        # strictly advancing row crosses each internal breakpoint.
        return cls(D,tuple(A))
    def moves(self,L):
        """Exact elementary row-marginal-preserving offer graph.
        Support changes possible without enumerating all d^d maps."""
        for (a,p),(b,q)in combinations(self.mass,2):
            J=tuple(i for i,(x,y)in enumerate(zip(a,b))if x!=y)
            if len(J)>1:
                for i in J:
                    L.work(len(a),len(self.mass)*len(a),"actual row coupling elementary move")
                    yield a,b,i,min(p,q)
    def swap(self,a,b,i,delta,L):
        """Subtract delta from a,b and add to one-coordinate exchanged
        a',b'. Every installed row marginal stays IDENTICAL."""
        A=dict(self.mass);a=check_map(self.dims,a);b=check_map(self.dims,b);d=L.checked(delta)
        if a==b or type(i)is not int or not 0<=i<len(a)or not 0<d<=min(A.get(a,0),A.get(b,0)):raise ValueError("actual feasible coupling move")
        x=a[:i]+(b[i],)+a[i+1:];y=b[:i]+(a[i],)+b[i+1:]
        if x==a or x==b:return self
        for g,w in ((a,-d),(b,-d),(x,d),(y,d)):A[g]=L.add(A.get(g,0),w)
        return Lift(self.dims,tuple((g,w)for g,w in A.items()if w))


def scan_lifts(bank,op_ids,K,L,cap):
    """Actual arbitrary typed installed Scan operation rows, common
    letter carrier K. Multiple operations can share the random map
    coupling; no fixed binary or linear recurrence family."""
    if not isinstance(bank,Bank)or type(K)is not int or K<1:raise ValueError("actual typed scan bank")
    I=tuple(op_ids)
    if not I or any(type(i)is not int or not 0<=i<len(bank.ops)for i in I):raise ValueError("actual scan operation references")
    O=tuple(bank.ops[i]for i in I);D=tuple(op.output for op in O)
    if any(op.inputs!=(d,K)for op,d in zip(O,D)):raise ValueError("actual finite state/letter scan type")
    # All offers share actual local row marginals; only joint map
    # probability can vary. Include cap for all retained lifts.
    A=[];n=0
    for k in range(K):
        if n+sum(d*d for d in D)>cap:raise Refused("actual scan row/coupling payload")
        Q=Lift.quantile(D,tuple(op.row((a,k),L)for op,d in zip(O,D)for a in range(d)),L,cap-n)
        n+=len(Q.mass)*(sum(D)+1)
        if n>cap:raise Refused("actual scan coupling bank payload")
        A.append(Q)
    return tuple(A)

@dataclass(frozen=True)
class System:
    """All actual reachable transformations, ordinary finite operation
    tables. IDs are opaque learned carrier values, not raw positions.
    Caller creates BPM persistent accumulator write and proper emitted
    head. Mapping a query result is internal deterministic, not an
    emitted law by itself."""
    dims:tuple
    states:tuple
    lifts:tuple
    init:object
    append:object
    apply:tuple
    concat:object
    cells:int
    def bank(self):return Bank((self.init,self.append)+self.apply+(()if self.concat is None else(self.concat,)))
    def physical_offer(self):return self.bank().wire()

def compile_system(lifts,L,cap,*,concatenate=False):
    """Finite semigroup closure, exact full fallback/refusal if actual
    transformation states/ticket cells do not fit. No CP or runtime
    gain claim without complete deployed model comparison."""
    A=tuple(lifts)
    if not A or any(not isinstance(x,Lift)or x.dims!=A[0].dims for x in A)or type(cap)is not int or cap<1 or type(concatenate)is not bool:raise ValueError("actual map system")
    D=A[0].dims;w=sum(D);K=len(A);base=sum(len(x.mass)*(w+1)for x in A)
    cap=min(cap,L.cells);N=[];I={}
    def admit(n):
        if n>cap:raise Refused("actual finite transformation payload cap")
    def put(g):
        i=I.get(g)
        if i is None:
            admit(base+2*(len(N)+1)*(w+1));i=len(N);I[g]=i;N.append(g)
        return i
    put(identity(D))
    # Multiplication by each actually supported generator; all
    # all semigroup values; restricted legal word languages may
    # need fewer (this unrestricted closure is conservative).
    G=tuple(sorted({g for a in A for g,p in a.mass}));admit(base+len(G)*(w+1)+2*(w+1));i=0
    while i<len(N):
        for g in G:
            put(compose(D,N[i],g));L.work(w,base+len(G)*(w+1)+2*len(N)*(w+1),"actual generated transformation closure")
        i+=1
    n=len(N);live=base+len(G)*(w+1)+2*n*(w+1)
    # Explicit ordinary categorical rows; actual dense construction
    # cost included before choosing new encoded representation.
    cells=n+n*n*K+n*sum(d*d for d in D)+(n*n*n if concatenate else 0)
    admit(live+2*cells+3*n)
    def point(j,m):return tuple(int(i==j)for i in range(m))
    init=Operation((),n,(point(0,n),));T=[]
    for a in N:
        for b in A:
            p=[F(0)]*n
            for g,x in b.mass:
                i=I[compose(D,a,g)];p[i]=L.add(p[i],x);L.work(w,live+cells,"actual persistent append map coupling")
            T.append(tickets(p,L))
    step=Operation((n,K),n,tuple(T));O=[]
    for d,(i,j)in zip(D,ranges(D)):
        O.append(Operation((n,d),d,tuple(point(g[i+a],d)for g in N for a in range(d))))
        L.work(n*d*d,live+cells,"actual deterministic shared map application")
    C=None
    if concatenate:
        C=Operation((n,n),n,tuple(point(I[compose(D,a,b)],n)for a in N for b in N))
        L.work(n*n*(n+w),live+cells,"actual semigroup concatenation")
    return System(D,tuple(N),A,init,step,tuple(O),C,cells)

