"""Exact lifetime-aware observable moment compiler for finite causal
stochastic gate fragments. Same portable semantic model; optional
execution representation, no new model format and no corpus.

Compile backwards through actual distinct-variable kernels; live
demand spaces multiply only where a variable is actually reused.
Forward mixed moments preserve correlations and exact normalization.
Unknown future boundary must request a certified sufficient/full
representation. Refusal leaves original exact fallback/replay.
"""
from dataclasses import dataclass
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from predictive_state_operations import Refused

def size(D,cap=None):
    n=1
    for d in D:
        if type(d)is not int or d<1:raise ValueError("actual finite tensor extent")
        if cap is not None and n>cap//d:raise Refused("actual observable tensor cell cap")
        n*=d
    return n
def tuples(D):return product(*(range(d)for d in D))
def idx(A,D):
    j=0
    for x,d in zip(A,D):
        if type(x)is not int or not 0<=x<d:raise ValueError("actual tensor index")
        j=j*d+x
    return j
def total(A,L):
    z=F(0)
    for x in A:z=L.add(z,x)
    return z
def dot(a,b,L):return total((L.mul(x,y)for x,y in zip(a,b)),L)
def prod(A,L):
    z=F(1)
    for x in A:z=L.mul(z,x)
    return z

class Budget:
    """Actual named retained numerical cells, not Python RSS/time."""
    def __init__(self,L,cap):
        if type(cap)is not int or cap<1:raise ValueError("actual compilation cell budget")
        self.L=L;self.cap=cap;self.live=0;self.peak=0;self.pool={};self.tables={}
    def admit(self,n):
        if n<0 or self.live+n>self.cap:raise Refused("actual observable compiler retained/scratch cap")
        self.peak=max(self.peak,self.live+n)
    def save(self,n):self.admit(n);self.live+=n
    def basis(self,S):
        R=tuple(S.rows);B=self.pool.get(R)
        if B is not None:return B
        r=len(R);d=S.d;self.admit(r*d+4*r*r+4*r);B=Basis.make(R,tuple(S.pivots),self.L)
        self.save(r*d+r*r+r);self.pool[R]=B;return B
    def table(self,D,K,fn):
        n=size(D,self.cap);self.admit(n*K+K)
        A=[]
        for x in tuples(D):
            r=tuple(map(self.L.checked,fn(x,self.L)))
            if len(r)!=K or min(r)<0 or total(r,self.L)!=1:raise ValueError("actual proper causal kernel row")
            A.append(r);self.L.work(K+len(D),self.live+len(A)*K,"actual semantic kernel table")
        A=tuple(A);key=(D,K,A);T=self.tables.get(key)
        if T is None:self.save(n*K);T=Table(D,K,A);self.tables[key]=T
        return T

class Span:
    """Exact independent function rows; first row constant one.
    Echelon pivots are independent evaluation coordinates."""
    def __init__(self,d,B):
        if type(d)is not int or d<1:raise ValueError("actual finite carrier")
        self.d=d;self.B=B;self.rows=[];self.e=[];self.pivots=[];B.admit(2*d);self.add((F(1),)*d)
    def add(self,f):
        L=self.B.L;self.B.admit(self.d);R=tuple(map(L.checked,f))
        if len(R)!=self.d:raise ValueError("actual observable function domain")
        if len(self.rows)==self.d:return False
        self.B.admit(2*self.d*(len(self.rows)+1));x=list(R)
        for p,g in zip(self.pivots,self.e):
            a=x[p]
            if a:x=[L.add(v,-L.mul(a,w))for v,w in zip(x,g)]
            L.work(self.d,self.B.live+2*self.d*len(self.rows),"actual exact function-span insertion")
        p=next((i for i,z in enumerate(x)if z),None)
        if p is None:return False
        a=x[p];self.rows.append(R);self.pivots.append(p);self.e.append(tuple(L.div(z,a)for z in x));return True
    def freeze(self):return self.B.basis(self)

def inverse(A,L):
    n=len(A);X=[list(r)+[F(int(i==j))for j in range(n)]for i,r in enumerate(A)]
    for i in range(n):
        j=next((j for j in range(i,n)if X[j][i]),None)
        if j is None:raise AssertionError("actual independent evaluation matrix")
        X[i],X[j]=X[j],X[i];p=X[i][i];X[i]=[L.div(x,p)for x in X[i]]
        for j in range(n):
            if i==j:continue
            q=X[j][i]
            if q:X[j]=[L.add(x,-L.mul(q,y))for x,y in zip(X[j],X[i])]
            L.work(2*n,2*n*n,"actual exact basis inverse")
    return tuple(tuple(r[n:])for r in X)

@dataclass(frozen=True)
class Basis:
    rows:tuple
    pivots:tuple
    inv:tuple # inverse of evaluation matrix E[pivot,basis]
    @classmethod
    def make(cls,R,P,L):
        if not R or len(P)!=len(R)or any(len(f)!=len(R[0])for f in R)or any(x!=1 for x in R[0]):raise ValueError("actual normalized observable basis")
        E=tuple(tuple(f[z]for f in R)for z in P);return cls(R,P,inverse(E,L))
    @property
    def dim(self):return len(self.rows[0])
    @property
    def rank(self):return len(self.rows)
    def coeff(self,f,L,verify=True):
        f=tuple(map(L.checked,f))
        if len(f)!=self.dim:raise ValueError("actual observable coordinate domain")
        a=tuple(f[z]for z in self.pivots);c=tuple(dot(r,a,L)for r in self.inv)
        if verify:
            for z in range(self.dim):
                L.work(self.rank,self.rank,"actual observable coordinate membership")
                if dot(c,tuple(r[z]for r in self.rows),L)!=f[z]:raise Refused("actual representation lacks required observable direction")
        return c

def full_rows(d):
    # Constant first; d−1 coordinate indicators suffice.
    return ((F(1),)*d,)+tuple(tuple(F(int(i==j))for j in range(d))for i in range(d-1))
def space(d,functions,B):
    if functions is None:
        B.admit(d*d+2*d*d);functions=full_rows(d)
    S=Span(d,B)
    for f in functions:S.add(f)
    return S.freeze()
def constants(d,B):return space(d,(),B)
def multiply(A,S,B):
    if A.dim!=S.dim:raise ValueError("actual same carrier pointwise functions")
    L=B.L;R=Span(A.dim,B);B.admit(2*A.dim*A.dim)
    for f in A.rows:
        for g in S.rows:
            R.add(tuple(L.mul(x,y)for x,y in zip(f,g)))
            if len(R.rows)==A.dim:return R.freeze()
    return R.freeze()

@dataclass(frozen=True)
class Table:
    dims:tuple
    output:int
    rows:tuple
    def row(self,x):return self.rows[idx(x,self.dims)]
    def pull(self,f,w,L):
        g=tuple(L.mul(a,b)for a,b in zip(f,w))
        return tuple(dot(r,g,L)for r in self.rows)

@dataclass(frozen=True)
class Gate:
    id:int
    dim:int
    parents:tuple # actual distinct IDs, aliases evaluated inside row
    row:object # pure actual row(tuple parent fine states,L)
    unaries:object=None # allowed span, None full; internal ((1,...,1),)
    def __post_init__(self):
        A=tuple(self.parents)
        if type(self.id)is not int or self.id<0 or type(self.dim)is not int or self.dim<1 or any(type(x)is not int or x<0 for x in A)or len(set(A))!=len(A)or self.id in A or not callable(self.row):raise ValueError("actual causal gate/parent identities")
        object.__setattr__(self,"parents",A)

@dataclass(frozen=True)
class Step:
    id:int
    parents:tuple
    table:Table
    weight:Basis
    before:tuple
    after:tuple # Basis or None (actual last use)
    output:Basis
    keep:bool
    def coefficients(self,a,j,w,L):
        """Actual transformed local positive kernel over prior moment
        coordinates. Signed coefficients only internal arithmetic.
        Span membership is certified by backward slice/product proof."""
        D=tuple(B.rank for B in self.before);N=size(D,L.cells)
        if len(a)!=len(self.parents)or not 0<=j<self.output.rank:raise ValueError("actual transformed gate coordinate")
        f=tuple(L.mul(x,y)for x,y in zip(self.output.rows[j],w));A=[]
        for x in product(*(B.pivots for B in self.before)):
            v=dot(self.table.row(x),f,L)
            for B,k,z in zip(self.after,a,x):
                if B is not None:v=L.mul(v,B.rows[k][z])
                elif k:raise ValueError("actual consumed parent's constant index")
            A.append(v);L.work(self.table.output+len(x),N,"actual gate evaluation on basis pivot grid")
        A=tuple(A)
        for i,B in enumerate(self.before):A,D=axis(A,D,i,B.inv,L)
        return A

@dataclass(frozen=True)
class Plan:
    initial:tuple # actual initial variables/bases still needed
    terminal:tuple
    steps:tuple
    compile_cells:int
    compile_peak:int
    token:object=None

def compile(initial_dims,gates,terminal,L,compile_cells,token=None):
    """Reverse lifetime demand calculus for actual finite fragment.

    initial_dims: id→carrier dim, includes boundary old variables.
    terminal: id→explicit desired functions, None full coordinate
              basis if unknown future (or certified quotient basis).
    Caller MUST include all future live state at boundary; known
    closed source doc may use empty terminal. Internal rows proper.
    """
    B=Budget(L,compile_cells);G=tuple(gates);D=dict(initial_dims);old=set(D)
    if any(type(v)is not int or v<0 or type(d)is not int or d<1 for v,d in D.items()):raise ValueError("actual initial typed variable domain")
    for g in G:
        if not isinstance(g,Gate)or g.id in D or any(v not in D for v in g.parents):raise ValueError("actual causal fragment topology")
        D[g.id]=g.dim
    if any(v not in D for v in terminal):raise ValueError("actual live boundary observer")
    Q={v:space(D[v],f,B)for v,f in terminal.items()};T=tuple(sorted(Q.items()));S=[]
    for g in reversed(G):
        keep=g.id in Q;out=Q.pop(g.id)if keep else constants(g.dim,B)
        W=space(g.dim,g.unaries,B);P=tuple(D[v]for v in g.parents);n=size(P,B.cap);table=B.table(P,g.dim,g.row)
        after=tuple(Q.get(v)for v in g.parents);C=[Span(d,B)for d in P]
        # All possible current unary factors lie in W. For each
        # needed output observer, add exact slices of K*(f*w).
        B.admit(n+sum(10*d*d+4*d for d in P)+g.dim) # all slot spans, multiplied spans, newly retained bases/inverses
        for f in out.rows:
            for w in W.rows:
                F0=table.pull(f,w,L);L.work(n*g.dim,n,"actual complete kernel observable pullback")
                for j,d in enumerate(P):
                    if len(C[j].rows)==d:continue
                    other=P[:j]+P[j+1:]
                    for x in tuples(other):
                        C[j].add(tuple(F0[idx(x[:j]+(z,)+x[j:],P)]for z in range(d)))
                        if len(C[j].rows)==d:break
        before=[]
        for v,A,F0 in zip(g.parents,after,C):
            z=F0.freeze();z=z if A is None else multiply(A,z,B);Q[v]=z;before.append(z)
        S.append(Step(g.id,g.parents,table,W,tuple(before),after,out,keep))
    if any(v not in old for v in Q):raise AssertionError("actual fragment birth elimination")
    return Plan(tuple(sorted(Q.items())),T,tuple(reversed(S)),B.live,B.peak,token)

def axis(A,D,i,M,L):
    """Exact tensor-axis linear map; M rows output, cols old axis."""
    d=D[i]
    if not M or any(len(r)!=d for r in M):raise ValueError("actual tensor axis map")
    E=D[:i]+(len(M),)+D[i+1:];n=size(E,L.cells)
    if len(A)!=size(D,L.cells)or len(A)+2*n>L.cells:raise Refused("actual tensor axis transform scratch")
    B=[]
    for x in tuples(E):
        r=M[x[i]];B.append(dot(r,tuple(A[idx(x[:i]+(z,)+x[i+1:],D)]for z in range(d)),L));L.work(d,len(A)+len(B),"actual observable tensor axis transform")
    return tuple(B),E

@dataclass(frozen=True)
class Component:
    ids:tuple
    bases:tuple
    values:tuple
    @property
    def dims(self):return tuple(B.rank for B in self.bases)
    def get(self,x):return self.values[idx(x,self.dims)]
    def rebase(self,bases,L):
        A=self.values;D=self.dims
        for i,(B,C)in enumerate(zip(self.bases,bases)):
            if B==C:continue
            M=tuple(B.coeff(f,L)for f in C.rows);A,D=axis(A,D,i,M,L)
        return Component(self.ids,tuple(bases),A)
    @classmethod
    def from_probability(cls,ids,bases,p,L):
        ids=tuple(ids);bases=tuple(bases);D=tuple(B.dim for B in bases);A=tuple(map(L.checked,p))
        if len(ids)!=len(bases)or len(A)!=size(D,L.cells)or min(A)<0 or total(A,L)!=1:raise ValueError("actual proper initial joint probability")
        for i,B in enumerate(bases):A,D=axis(A,D,i,B.rows,L)
        return cls(ids,bases,A)
    def to_probability(self,L):
        A=self.values;D=self.dims
        for i,B in enumerate(self.bases):
            if B.rank!=B.dim:raise Refused("actual projected state not invertible; replay/migration required")
            I={z:j for j,z in enumerate(B.pivots)}
            M=tuple(tuple(B.inv[j][I[z]]for j in range(B.rank))for z in range(B.dim));A,D=axis(A,D,i,M,L)
        if min(A)<0 or total(A,L)!=1:raise AssertionError("actual recovered full probability")
        return A
    def marginal(self,keep,L):
        K=tuple(i for i,v in enumerate(self.ids)if v in keep);E=tuple(self.dims[i]for i in K);n=size(E,L.cells)
        if len(self.values)+n>L.cells:raise Refused("actual moment marginal scratch")
        I={j:i for i,j in enumerate(K)};A=tuple(self.get(tuple(x[I[j]]if j in I else 0 for j in range(len(self.ids))))for x in tuples(E))
        return Component(tuple(self.ids[i]for i in K),tuple(self.bases[i]for i in K),A)
    def split(self,left,L):
        X=frozenset(left);Y=frozenset(self.ids)-X
        if not X or not Y or not X.issubset(self.ids):raise ValueError("actual nonempty observable split")
        A=self.marginal(X,L);B=self.marginal(Y,L);I={v:i for i,v in enumerate(self.ids)}
        for x,z in zip(tuples(self.dims),self.values):
            L.work(1,len(self.values)+len(A.values)+len(B.values),"actual exact observable product split")
            if z!=L.mul(A.get(tuple(x[I[v]]for v in A.ids)),B.get(tuple(x[I[v]]for v in B.ids))):return None
        return A,B

class State:
    """Exact normalized projected mixed-moment components. Components
    assert product of required observable tensors (not necessarily
    fine hidden independence under a reduced basis)."""
    def __init__(self,L):self.L=L;self.C={};self.owner={};self.cells=0
    def clone(self):
        Q=State(self.L);Q.C=self.C.copy();Q.owner=self.owner.copy();Q.cells=self.cells;return Q
    def install(self,C):
        if not C.ids:return
        if len(C.ids)!=len(C.bases)or C.ids!=tuple(sorted(set(C.ids)))or any(v in self.owner for v in C.ids)or len(C.values)!=size(C.dims,self.L.cells)or C.values[0]!=1:raise ValueError("actual normalized disjoint observable component")
        if self.cells+len(C.values)>self.L.cells:raise Refused("actual retained observable moment cells")
        k=C.ids[0];self.C[k]=C;self.cells+=len(C.values)
        for v in C.ids:self.owner[v]=k
    def remove(self,k):
        C=self.C.pop(k);self.cells-=len(C.values)
        for v in C.ids:del self.owner[v]
    def prepare_initial(self,plan):
        """Exact projection from existing sufficiently rich state.
        Only a successful clone should replace incumbent."""
        E=dict(plan.initial);L=self.L
        if any(v not in self.owner for v in E):raise ValueError("actual missing initial variable")
        Q=State(L)
        for C in self.C.values():
            K=set(C.ids)&E.keys()
            if not K:continue
            if self.cells+Q.cells+4*len(C.values)>L.cells:raise Refused("actual boundary projection plus original fallback state")
            D=C.marginal(K,L);D=D.rebase(tuple(E[v]for v in D.ids),L);Q.install(D)
        return Q
    def step(self,S,w):
        L=self.L;w=tuple(map(L.checked,w))
        if len(w)!=S.table.output or min(w)<0:raise ValueError("actual positive emitted unary likelihood")
        S.weight.coeff(w,L) # runtime must be in declared full/actual span
        if S.id in self.owner:raise ValueError("actual fresh emitted/internal variable")
        K=tuple(sorted(set(self.owner[v]for v in S.parents)));C=tuple(self.C[k]for k in K)
        old={v:B for A in C for v,B in zip(A.ids,A.bases)}
        if any(old[v]!=B for v,B in zip(S.parents,S.before)):raise ValueError("actual compiled pre-gate demand basis mismatch")
        after=dict(zip(S.parents,S.after));D={v:(after[v]if v in after else B)for v,B in old.items()if v not in after or after[v]is not None}
        if S.keep:D[S.id]=S.output
        X=tuple(sorted(D));Bs=tuple(D[v]for v in X);E=tuple(B.rank for B in Bs)
        N=size(E,L.cells);P=tuple(B.rank for B in S.before);p=size(P,L.cells);a=size(tuple(B.rank if B is not None else 1 for B in S.after),L.cells)*(S.output.rank if S.keep else 1)
        # Old moment state, new vector/normalized copy, local pivot and
        # axis-transform scratch. Optional coefficient bank if fits.
        need=self.cells+2*N+3*p
        if need>L.cells:raise Refused("actual observable gate transient cells")
        cache={}if a*p<=L.cells-need else None
        A=[]
        for x in tuples(E):
            R=dict(zip(X,x));u=tuple(R[v]if B is not None else 0 for v,B in zip(S.parents,S.after));j=R[S.id]if S.keep else 0;key=(u,j)
            coef=None if cache is None else cache.get(key)
            if coef is None:
                coef=S.coefficients(u,j,w,L)
                if cache is not None:cache[key]=coef
            z=F(0)
            for y,c in zip(tuples(P),coef):
                if not c:continue
                I=dict(zip(S.parents,y));v=prod((B.get(tuple(I[t]if t in I else R[t]for t in B.ids))for B in C),L)
                z=L.add(z,L.mul(c,v));L.work(len(C)+len(old)+1,need,"actual projected mixed-moment contraction")
            A.append(z)
        z=A[0]
        if z<0:raise AssertionError("actual exact nonnegative local mass")
        if not z:return F(0)
        B=Component(X,Bs,tuple(L.div(x,z)for x in A))
        for k in K:self.remove(k)
        self.install(B);return z
    def try_split(self,k,left):
        """Optional exact same-observer factorization; never assume
        pairwise independence or hidden fine-state independence."""
        C=self.C[k];L=self.L
        X=frozenset(left);Y=frozenset(C.ids)-X
        if not X or not Y or not X.issubset(C.ids):raise ValueError("actual nonempty component split")
        a=size(tuple(d for v,d in zip(C.ids,C.dims)if v in X),L.cells);b=size(tuple(d for v,d in zip(C.ids,C.dims)if v in Y),L.cells)
        if self.cells+a+b>L.cells:return False
        z=C.split(X,L)
        if z is None:return False
        self.remove(k)
        for A in z:self.install(A)
        return True

def quote(plan,initial_components=None):
    """Named tensor geometry for direct full probability vs compiled
    moment route on this actual finite fragment. Work proxy only:
    actual row/basis/limb/instruction costs and preparation separate.
    Structural touched-component merges, no guessed independence."""
    E=dict(plan.initial);I=tuple(E)
    # Unknown boundary correlation uses one conservative component;
    # caller may supply an ACTUAL certified product partition.
    A=(I,)if initial_components is None and I else()if initial_components is None else tuple(tuple(x)for x in initial_components)
    if set(v for c in A for v in c)!=set(I)or sum(map(len,A))!=len(I)or any(not c for c in A):raise ValueError("actual boundary component partition")
    def analyze(moment):
        C={min(c):{v:(E[v].rank if moment else E[v].dim)for v in c}for c in A};owner={v:k for k,c in C.items()for v in c};peak=sum(size(tuple(x.values()))for x in C.values());work=0
        for S in plan.steps:
            K=set(owner[v]for v in S.parents);D={v:d for k in K for v,d in C[k].items()};old=size(tuple(D.values()));p=size(tuple(B.rank if moment else B.dim for B in S.before))
            for v,B in zip(S.parents,S.after):
                if B is None:del D[v]
                elif moment:D[v]=B.rank
            if S.keep:D[S.id]=S.output.rank if moment else S.output.dim
            n=size(tuple(D.values()));live=sum(size(tuple(x.values()))for x in C.values());J=size(tuple(B.rank if B is not None else 1 for B in S.after))*(S.output.rank if S.keep else 1)
            if moment:
                # coefficient cache as upper-independent work route:
                # recompute for each output coordinate (safe proxy).
                work+=n*p*(1+S.table.output+sum(B.rank for B in S.before)+len(K))
                peak=max(peak,live+2*n+3*p)
            else:
                k=old*S.output.dim;work+=k;peak=max(peak,live+2*k)
            for k in K:
                for v in C[k]:owner.pop(v,None)
                del C[k]
            if D:
                k=min(D);C[k]=D
                for v in D:owner[v]=k
        return dict(state_peak=peak,named_work_proxy=work)
    return dict(full=analyze(False),moment=analyze(True),compile_cells=plan.compile_cells,compile_peak=plan.compile_peak)

def select(plan,*,state_cells,preparation_allowed,initial_components=None,work_preference=None):
    """No invented scalar weighting. Exact semantic offers; choose
    forced feasible route under offered named geometry. This is not impossibility for
    other execution routes. If both fit and tradeoff uncertain, retain ordinary full route
    unless caller measured/declared decision callback.
    """
    Q=quote(plan,initial_components);a,b=Q["full"],Q["moment"]
    if type(state_cells)is not int or state_cells<1 or type(preparation_allowed)is not bool:raise ValueError("actual representation resource contract")
    m=preparation_allowed and b["state_peak"]<=state_cells;f=a["state_peak"]<=state_cells
    if m and not f:return "moment",Q
    if f and not m:return "full",Q
    if not f and not m:return "refused",Q
    # Work fields are named proxies, not time guarantees. Only
    # explicit caller policy may trade actual preparation/exec.
    if work_preference is not None and work_preference(Q):return "moment",Q
    return "full",Q

