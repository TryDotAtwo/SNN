"""Exact positive all-use stochastic conditional row support birth.

Actual full LSP/LKP/LCP observed effect Trace, with already bound old
RSG/other target boxes. Edit p -> (1-eps)p + eps q on actual selected
physical row or input row. Multiple disjoint row edits share eps.

Per complete reset root:
 Z = original positive likelihood ratio;
 T = old row-use marked mass (each selected use counted);
 S = exactly one selected operation row replaced by q (all others old);
 U = optional one S + one OTHER selected-old-use mark.
All computed through actual correlated effect matrices, no hidden
independence, including output support absent from original. Hash-cons
DAG uses count each argument occurrence. Finite directed lower uses
integer convex interpolation for old/new selected-use counts:
 old contribution >= Z E_lower[(1-eps)^m],
 single insertion >= eps S E_lower[(1-eps)^other_m].
Higher insertions nonnegative. No exclusion from negative first-order.
Actual rectangular positive unnormalized mixture upper for all eps
in [a,b], and exact point replay of selected proper candidate law.
No raw IO, no physical code fee assumed; owner encodes/decodes CP.

A positive prior/head/op numeric cache may be reused ONLY same actual
Trace/physical bank/arithmetic. General last-use base recomputation
fallback. All likelihood marks count actual use occurrences, not
independent aliases or teacher labels.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter
from math import prod,lcm,gcd
from latent_stack_language import Op,Tickets,_plus,effect,matrix_compose
import latent_stack_effect_circuit as FX
from latent_rule_provenance import Arena
from joint_latent_parse import Arithmetic,Refused
from bayesian_marked_forest import guard
from predictive_state_operations import ticks

def f(x):
    if type(x)is int or isinstance(x,F):return F(x)
    raise ValueError("actual rational row proposal")

def flat(M,o,X):
    if len(X)!=len(o.inputs):raise ValueError("actual typed row argument tuple")
    j=0
    for t,x in zip(o.inputs,X):
        n=M.types[t].dim
        if type(x)is not int or not 0<=x<n:raise ValueError("actual typed row value")
        j=j*n+x
    return j

def unflat(M,o,j):
    Q=[]
    for t in reversed(o.inputs):j,x=divmod(j,M.types[t].dim);Q.append(x)
    if j:raise ValueError("actual complete flat row")
    return tuple(reversed(Q))

@dataclass(frozen=True)
class Edit:
    op:int
    kind:str # physical (row -1 shared default or actual override), input flat
    row:int
    q:Tickets
    def __post_init__(self):
        if type(self.op)is not int or self.op<0 or self.kind not in("physical","input")or type(self.row)is not int or self.row<(-1 if self.kind=="physical"else 0)or not isinstance(self.q,Tickets):raise ValueError("actual stochastic conditional row edit")

class Direction:
    def __init__(self,M,edits,*,owner_certified=False):
        if owner_certified is not True or M.mode:raise ValueError("actual decoded full tied latent model")
        self.M=M;self.contract=(M.structural(),M.prior,M.heads,M.ops);self.edits=tuple(edits);self.by={};self.explicit={};self.mask=0
        if not self.edits or any(not isinstance(e,Edit)for e in self.edits):raise ValueError("actual nonempty conditional row proposal")
        for e in self.edits:
            if e.op>=len(M.ops):raise ValueError("actual physical op ID")
            o=M.ops[e.op];e.q.check(M.types[o.output].dim);P,Q=self.by.setdefault(e.op,({},{}))
            if e.kind=="physical":
                if o.default is None or e.row!=-1 and e.row not in dict(o.rows)or e.row in P:raise ValueError("actual existing physical row selector")
                P[e.row]=e
            else:
                if e.row>=prod(M.types[t].dim for t in o.inputs)or e.row in Q:raise ValueError("actual distinct input-row selector")
                Q[e.row]=e
            self.mask|=1<<(1+len(M.types)+e.op)
        for i,(P,Q)in self.by.items():
            D=dict(M.ops[i].rows);self.explicit[i]=frozenset(D)
            if any((j if j in D else -1)in P for j in Q):raise ValueError("overlapping physical/input row edits require actual combined row proposal")
    def match(self,i,X):
        P,Q=self.by[i];o=self.M.ops[i];j=flat(self.M,o,X);e=Q.get(j)
        if e is not None:return e
        return P.get(j if j in self.explicit[i]else -1)
    def check(self,M):
        if M is not self.M or self.contract!=(M.structural(),M.prior,M.heads,M.ops):raise ValueError("actual same decoded anchor bank, not just shape")

class ChangedOp:
    """Positive source-bound evaluation wrapper, never an invented
    proper CP. Mark rows may have sum0; interval upper rows sum>1."""
    def __init__(self,D,i,kind,a=F(1),b=F(1)):
        self.D=D;self.i=i;self.o=D.M.ops[i];self.inputs=self.o.inputs;self.output=self.o.output;self.kind=kind;self.a=f(a);self.b=f(b)
        if kind not in("new","old","mix")or min(self.a,self.b)<0:raise ValueError("actual positive marked row or mixture envelope")
    def evaluator(self,types,A,physical=None):
        D=self.D;i=self.i;R=self.o.evaluator(types,A,physical);Z={};a=A.number(self.a);b=A.number(self.b)
        def row(X):
            e=D.match(i,X)
            if e is None:return R(X) if self.kind=="mix"else ()
            if self.kind=="old":return R(X)
            q=Z.get(e)
            if q is None:q=e.q.probs(A);Z[e]=q
            if self.kind=="new":return q
            H=Arena(A.L);S={}
            try:
                if self.a:
                    for j,v in R(X):_plus(S,j,A.mul(a,v),A,H)
                if self.b:
                    for j,v in q:_plus(S,j,A.mul(b,v),A,H)
                return tuple(sorted(S.items()))
            finally:H.close()
        return row

def plus_terms(shape,terms,A,H):
    """Stream positive matrix summands. Returned None = exact zero
    tangent (no contribution), not omitted positive mass."""
    D={};R=Arena(A.L)
    try:
        for make in terms:
            Q=Arena(A.L)
            try:
                X=make(Q)
                if X is None:continue
                if len(X)!=shape[0]:raise ValueError("actual marker effect shape")
                for i,row in enumerate(X):
                    if row:
                        if i not in D:R.add(1);D[i]={}
                        for j,p in row:_plus(D[i],j,p,A,R)
            finally:Q.close()
        if not D:return None
        H.add(shape[0]+3*sum(map(len,D.values())))
        return tuple(tuple(sorted(D.get(i,{}).items()))for i in range(shape[0]))
    finally:R.close()

def reachable(T,L,H):
    J=set(T.roots);Q=list(J);U=Counter();H.add(2*len(J))
    while Q:
        i=Q.pop();L.charge()
        for j in T.nodes[i].children:
            if j not in U:H.add(2)
            U[j]+=1
            if j not in J:H.add(2);J.add(j);Q.append(j)
    H.add(len(J));return tuple(sorted(J)),U

def cache_check(C,T,M,A):
    if C is not None and(not isinstance(C,FX.Cache)or not C.valid or C.T is not T or C.M is not M or C.A is not A or C.bank!=(M.prior,M.heads,M.ops)):raise ValueError("actual same numeric effect cache and source binding")

@dataclass(frozen=True)
class Bundle:
    base:object
    new:object
    old:object
    mixed:object
    n:int # structural selected physical op invocation upper

@dataclass(frozen=True)
class Root:
    node:int
    count:int
    n:int
    Z:tuple
    S:tuple
    T:tuple
    U:object

@dataclass(frozen=True)
class Marks:
    source:object
    trace:object
    direction:object
    roots:tuple
    mixed:bool
    receipt:dict

def _marker(M,D,node,B,A,H,mixed):
    k=node.kind;C=tuple(B[j]for j in node.children);V=tuple(q.base for q in C);n=sum(q.n for q in C)
    local=k==3 and node.args[0]in D.by
    if local:n+=1
    if not n:return None,None,None,0
    def combine(X,R):
        if k==2:return matrix_compose(X[0],X[1],A,R)
        if k==3:return effect(M,M.ops[node.args[0]],X,A,R)
        raise AssertionError("actual marker ancestor effect")
    def child(a,i,z):return a[:i]+(z,)+a[i+1:]
    def first(tag):
        for i,q in enumerate(C):
            w=getattr(q,tag)
            if w is not None:
                yield lambda R,i=i,w=w:combine(child(V,i,w),R)
        if local:
            o=ChangedOp(D,node.args[0],tag)
            yield lambda R,o=o:effect(M,o,V,A,R)
    S=plus_terms(node.shape,first("new"),A,H);T=plus_terms(node.shape,first("old"),A,H)
    if not mixed:return S,T,None,n
    def second():
        for i,q in enumerate(C):
            if q.mixed is not None:
                yield lambda R,i=i,q=q:combine(child(V,i,q.mixed),R)
            if q.new is not None:
                for j,r in enumerate(C):
                    if i!=j and r.old is not None:
                        yield lambda R,i=i,j=j,q=q,r=r:combine(child(child(V,i,q.new),j,r.old),R)
            if local:
                if q.old is not None:
                    o=ChangedOp(D,node.args[0],"new")
                    yield lambda R,o=o,i=i,q=q:effect(M,o,child(V,i,q.old),A,R)
                if q.new is not None:
                    o=ChangedOp(D,node.args[0],"old")
                    yield lambda R,o=o,i=i,q=q:effect(M,o,child(V,i,q.new),A,R)
    U=plus_terms(node.shape,second(),A,H);return S,T,U,n

def _mass(X,A):
    return A.zero if X is None else A.sum(p for j,p in X[0])

def marks(T,M,D,A,*,mixed=False,cache=None):
    if not isinstance(A,Arithmetic)or getattr(A,"support_only",False):raise ValueError("actual numeric directed arithmetic, not symbolic parameter circuit")
    D.check(M);T.check(M);cache_check(cache,T,M,A);L=A.L;H=Arena(L);B={};V={};Q={};held={};visited=0
    try:
        J,U=reachable(T,L,H)
        for i in J:
            R=Arena(L)
            try:
                X=cache.D[i]if cache is not None else FX.value(T,M,i,V,A,R)
                node=T.nodes[i]
                if node.deps&D.mask:S,W,Y,n=_marker(M,D,node,B,A,R,mixed)
                else:S=W=Y=None;n=0
                q=Bundle(X,S,W,Y,n)
                if i in T.roots:
                    z=_mass(X,A)
                    if z[0]<=0:raise Refused("actual positive anchor source mass unresolved")
                    a,b,c=_mass(S,A),_mass(W,A),_mass(Y,A)if mixed else None
                    H.add(12);Q[i]=Root(i,T.roots[i],n,z,a,b,c)
                if U[i]:
                    k=4+(0 if cache is not None else FX.cells(X))+sum(FX.cells(v)for v in(S,W,Y)if v is not None)
                    H.add(k);held[i]=k;B[i]=q;V[i]=X
                for j in node.children:
                    U[j]-=1
                    if not U[j]:H.drop(held.pop(j));del B[j];del V[j]
                visited+=1
            finally:R.close()
        return Marks(T.source_token,T,D,tuple(Q[i]for i in sorted(Q)),bool(mixed),dict(evaluated=visited,named=L.receipt()))
    finally:H.close()

def power(x,n,A):
    z=A.one
    while n:
        if n&1:z=A.mul(z,x)
        n//=2
        if n:x=A.mul(x,x)
    return z

def _rational(x,L):
    # Decimal directed endpoint -> exact F only with admissible exponent.
    if not isinstance(x,(F,int)):
        q=x.as_tuple();e=q.exponent
        if type(e)is not int:raise Refused("actual finite directed endpoint")
        if L.bits is not None and 4*(len(q.digits)+abs(e)+1)>L.bits:raise Refused("actual decimal endpoint limb expansion")
    z=F(x);guard(L,z);return z

def interpolated(base,mean_upper,n,A):
    """Integer convex envelope of k -> base**k, 0<base<=1.
    Monotone in actual clipped upper E[k], exact positive directed."""
    try:m=min(F(n),max(F(0),_rational(mean_upper,A.L)))
    except Refused:m=F(n) # coarser valid maximum if conversion too wide
    k=m.numerator//m.denominator;v=m-k
    p=power(base,k,A)
    if not v:return p
    return A.add(A.mul(A.number(1-v),p),A.mul(A.number(v),A.mul(p,base)))

def finite_lower(X,epsilon,A,bits):
    """Directed complete source finite log-ratio LOWER vs anchor.
    Includes exact first-order count correction, optional mixed U
    tightening, omits only >=2 insertion trajectories. Not exclusion."""
    if not isinstance(A,Arithmetic)or getattr(A,"support_only",False):raise ValueError("actual numeric directed mark arithmetic")
    e=f(epsilon)
    if not 0<=e<1 or type(bits)is not int or bits<1:raise ValueError("actual strict finite row mixture")
    base=A.number(1-e);l=0
    for r in X.roots:
        if not r.n:z=A.one
        else:
            old=A.div(r.T,r.Z);z=interpolated(base,old[1],r.n,A)
            if r.S[0]>0 and e:
                a=A.div(r.S,r.Z);m=(r.n-1)if r.U is None else A.div(r.U,r.S)[1]
                b=interpolated(base,m,r.n-1,A);z=A.add(z,A.mul(A.number(e),A.mul(a,b)))
        if z[0]<=0:raise Refused("actual positive finite birth lower unresolved")
        q=ticks(_rational(z[0],A.L),bits)[0];l+=r.count*q
    return dict(raw_lower_ticks=l,scale_bits=bits,roots=len(X.roots),source=X.source)

def direction_log_derivative(X,A):
    """Actual global tied first derivative in natural-log units;
    directed S/Z - T/Z pair, no division by absent transition."""
    if not isinstance(A,Arithmetic)or getattr(A,"support_only",False):raise ValueError("actual numeric directed mark arithmetic")
    L=A.L;a=b=F(0)
    for r in X.roots:
        s=A.div(r.S,r.Z);t=A.div(r.T,r.Z)
        a+=r.count*(_rational(s[0],L)-_rational(t[1],L));b+=r.count*(_rational(s[1],L)-_rational(t[0],L));guard(L,a,b)
    return a,b

def envelope(T,M,D,A,lo,hi,*,upper=True,cache=None):
    """Pointwise positive unnormalized source bound for any eps in
    [lo,hi]. At equal endpoints actual proper edited row law. No
    physical codec claim. Same actual public content-selected trace."""
    if not isinstance(A,Arithmetic)or getattr(A,"support_only",False):raise ValueError("actual numeric directed envelope arithmetic")
    D.check(M);T.check(M);cache_check(cache,T,M,A);a,b=map(f,(lo,hi))
    if not 0<=a<=b<=1:raise ValueError("actual common row mixture interval")
    x,y=(1-a,b)if upper else(1-b,a);L=A.L;H=Arena(L);V={};Q={};held={}
    try:
        J,U=reachable(T,L,H)
        for i in J:
            node=T.nodes[i];R=Arena(L)
            try:
                unchanged=cache is not None and not node.deps&D.mask
                if unchanged:W=cache.D[i]
                elif node.kind==3 and node.args[0]in D.by:W=effect(M,ChangedOp(D,node.args[0],"mix",x,y),tuple(V[j]for j in node.children),A,R)
                else:W=FX.value(T,M,i,V,A,R)
                if i in T.roots:H.add(3);Q[i]=_mass(W,A)
                if U[i]:
                    n=1+(0 if unchanged else FX.cells(W));H.add(n);held[i]=n;V[i]=W
                for j in node.children:
                    U[j]-=1
                    if not U[j]:H.drop(held.pop(j));del V[j]
            finally:R.close()
        return FX.Result(T.source_token,tuple((Q[i],c)for i,c in sorted(T.roots.items())),"support-envelope",dict(interval=(a,b),upper=upper,named=L.receipt()))
    finally:H.close()
