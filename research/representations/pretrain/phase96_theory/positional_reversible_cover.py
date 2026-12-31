"""Neutral learned reversible positional state cover (PCV1).
Uniform clone fibers over old reachable permutation action; canonical old
spanning-tree gauge, implicit identity tree transports; remaining loop
cocycles arbitrary learned shared permutations. Old law neutral under
projection, with actual compact clone-only or full-state grid refinement.
"""
from positional_state_learning import *
from dataclasses import dataclass
from functools import lru_cache

@lru_cache(None)
def tree_contexts(L):
    if not L.reversible:raise ValueError('old reversible action required')
    seen={0};Q=[0];E=[]
    for s in Q:
        for c in range(256):
            t=L.delta(c)[s]
            if t not in seen:seen.add(t);Q.append(t);E.append((s,c,t))
    if len(seen)!=L.n:raise ValueError('old action must be reachable')
    return tuple(E)

@dataclass(frozen=True)
class Cocycle:
    old:Library;r:int;default:tuple;groups:tuple=()
    # groups are sorted (tuple context IDs, permutation row), no tree contexts
    def __post_init__(self):
        if type(self.r)is not int or self.r<1 or len(self.default)!=self.r or set(self.default)!=set(range(self.r)):raise ValueError('permutation fiber')
        T={s*256+c for s,c,t in tree_contexts(self.old)};seen=set();prev=-1;rows=set()
        for A,row in self.groups:
            if not A or A!=tuple(sorted(set(A)))or A[0]<=prev or any(type(a)is not int or not 0<=a<self.old.n*256 or a in T for a in A)or seen.intersection(A)or len(row)!=self.r or set(row)!=set(range(self.r))or row==self.default or row in rows:raise ValueError('canonical cocycle bank')
            seen.update(A);prev=A[0];rows.add(row)
    @property
    def tree(self):return frozenset(s*256+c for s,c,t in tree_contexts(self.old))
    @property
    def width(self):return wbits(self.old.n*256)
    def delta_id(self,k):
        if k in self.tree:return tuple(range(self.r))
        for A,r in self.groups:
            if k in A:return r
        return self.default
    def step(self,state,c):
        s,k=state;return self.old.delta(c)[s],self.delta_id(s*256+c)[k]
    def state(self,w):
        z=(0,0)
        for c in w:z=self.step(z,c)
        return z
    def keyset(self,A):return put(len(A))+pack(A,self.width)
    def wire(self):
        return b'CVC1'+put(self.r)+field(op_wire(self.default))+put(len(self.groups))+b''.join(self.keyset(A)+field(op_wire(row))for A,row in self.groups)
    @classmethod
    def read(cls,z,old):
        if z[:4]!=b'CVC1':raise ValueError('cocycle magic')
        r,p=get(z,4);b,p=readfield(z,p);D=op_read(b,r);n,p=get(z,p);R=[]
        for _ in range(n):
            k,p=get(z,p)
            if k>old.n*256:raise ValueError('context count')
            A,p=unpack(z,p,k,wbits(old.n*256));b,p=readfield(z,p);R.append((A,op_read(b,r)))
        X=cls(old,r,D,tuple(R))
        if p!=len(z)or X.wire()!=z:raise ValueError('canonical cocycle')
        return X
    def reachable(self):
        Q=[(0,0)];C=set(Q)
        for x in Q:
            for c in range(256):
                y=self.step(x,c)
                if y not in C:C.add(y);Q.append(y)
        return frozenset(C)

def make_cocycle(old,r,d,groups):
    D=defaultdict(set)
    T={s*256+c for s,c,t in tree_contexts(old)}
    for A,row in groups:
        if row!=d:D[row].update(a for a in A if a not in T)
    return Cocycle(old,r,d,tuple(sorted((tuple(sorted(A)),row)for row,A in D.items()if A)))

def normalize_gauge(old,r,phi):
    """Any true projection-preserving reversible lift can be written in
    canonical tree gauge. gamma_s maps old clone coordinates to new ones.
    Tree choice from decoded old action, not fitted to test."""
    I=tuple(range(r));G={0:I};T=tree_contexts(old)
    for s,c,t in T:
        p=tuple(phi(s,c))
        if set(p)!=set(I)or len(p)!=r:raise ValueError('fiber permutation')
        a=[0]*r
        for i,j in enumerate(p):a[j]=G[s][i]
        G[t]=tuple(a)
    rows=defaultdict(list);tree={s*256+c for s,c,t in T}
    for s in range(old.n):
        for c in range(256):
            t=old.delta(c)[s];p=tuple(phi(s,c))
            if set(p)!=set(I)or len(p)!=r:raise ValueError('fiber permutation')
            a=[0]*r
            for i in range(r):a[G[s][i]]=G[t][p[i]]
            a=tuple(a);k=s*256+c
            if k in tree:assert a==I
            else:rows[a].append(k)
    groups=tuple((tuple(A),row)for row,A in rows.items())
    X=min((make_cocycle(old,r,d,groups)for d in set(rows)|{I}),key=lambda z:(len(z.wire()),z.wire()))
    return tuple(G[i]for i in range(old.n)),X

def transport_changes(changes,gamma,r):
    def f(x):s,k=divmod(x,r);return s*r+gamma[s][k]
    return tuple(sorted((f(q),f(k),t)for q,k,t in changes))

def context_trie(T,old):
    Z=[0]*T.n;E=[];eq=[];tree={s*256+c for s,c,t in tree_contexts(old)}
    for a,c,b in T.edges:
        s=Z[a];Z[b]=old.delta(c)[s];k=s*256+c
        E.append((a,k,b))
        if k in tree:eq.append((a,b))
    # Same observed prefix nodes; context-specific op labels are virtual
    # integer IDs, not new raw symbols.
    class Q:pass
    U=Q();U.n=T.n;U.edges=tuple(E);U.paths=T.paths
    return U,tuple(Z),tuple(eq)

def clone_traces(T,old,maxr=None,exact=None,equalities=(),inequalities=(),B=None):
    Q,Z,E=context_trie(T,old)
    return traces(Q,True,maxr,tuple(equalities)+E,inequalities,B,exact_states=exact)

def min_cocycle(old,trace,B=None):
    T={s*256+c for s,c,t in tree_contexts(old)};P=[]
    for k,R in trace.partial:
        if k in T:
            if any(a!=b for a,b in R):raise ValueError('tree identity constraint')
        else:P.append((k,R))
    r=trace.n;w=wbits(old.n*256)
    X,S=min_operation_bank(r,P,True,lambda d,G:make_cocycle(old,r,d,G),lambda A:put(len(A))+pack(A,w),B)
    X=Cocycle.read(X.wire(),old)
    for k,R in trace.partial:assert all(X.delta_id(k)[a]==b for a,b in R)
    return X,S

@dataclass(frozen=True)
class CoverModel:
    old:StateModel;cocycle:Cocycle;s:int=1;mode:int=0;changes:tuple=()
    # mode0 clone-only shared readout; mode1 full lifted state readout
    def __post_init__(self):
        n=self.n
        if self.cocycle.old!=self.old.library or type(self.s)is not int or self.s<1 or self.mode not in(0,1)or self.changes!=tuple(sorted(set(self.changes)))or len({(a,b)for a,b,t in self.changes})!=len(self.changes)or any(type(a)is not int or type(b)is not int or not(0<=a<n and 0<=b<n)or type(t)is not int or t<0 or t==self.default for a,b,t in self.changes):raise ValueError('cover model')
    @property
    def n(self):return self.cocycle.r if self.mode==0 else self.cocycle.r*self.old.n
    @property
    def r(self):return self.cocycle.r
    @property
    def default(self):return self.s-1
    @property
    def K(self):return self.old.K
    @property
    def g(self):return self.old.g
    @property
    def base(self):return self.old.base
    def prefix(self):return b'PCV1'+field(self.old.wire())+field(self.cocycle.wire())+put(self.s)+bytes((self.mode,))
    def sparse_price(self):k=len(self.changes);return len(self.prefix())+1+ul(k)+(2*wbits(self.n)*k+7)//8+sum(ul(t)for a,b,t in self.changes)
    def dense_price(self):return len(self.prefix())+1+self.n*self.n*ul(self.default)+sum(ul(t)-ul(self.default)for a,b,t in self.changes)
    def wire(self):
        z=self.prefix()
        if self.sparse_price()<=self.dense_price():z+=b'\0'+put(len(self.changes))+pack(tuple(v for a,b,t in self.changes for v in(a,b)),wbits(self.n))+b''.join(put(t)for a,b,t in self.changes)
        else:
            C={(a,b):t for a,b,t in self.changes};z+=b'\1'+b''.join(put(C.get((a,b),self.default))for a in range(self.n)for b in range(self.n))
        assert len(z)==min(self.sparse_price(),self.dense_price())
        return z
    @classmethod
    def read(cls,z,old):
        if z[:4]!=b'PCV1':raise ValueError('cover magic')
        x,p=readfield(z,4)
        if x!=old.wire():raise ValueError('old CP')
        b,p=readfield(z,p);C=Cocycle.read(b,old.library);s,p=get(z,p)
        if p+2>len(z):raise ValueError('cover matrix')
        mode=z[p];tag=z[p+1];p+=2;X=cls(old,C,s,mode);n=X.n;R=[]
        if tag==0:
            k,p=get(z,p)
            if k>n*n or k>len(z)-p:raise ValueError('cover sparse count')
            A,p=unpack(z,p,2*k,wbits(n))
            for a,b in zip(A[::2],A[1::2]):t,p=get(z,p);R.append((a,b,t))
        elif tag==1:
            if n*n>len(z)-p:raise ValueError('cover dense extent')
            for a in range(n):
                for b in range(n):
                    t,p=get(z,p)
                    if t!=s-1:R.append((a,b,t))
        else:raise ValueError('cover matrix mode')
        X=cls(old,C,s,mode,tuple(R))
        if p!=len(z)or X.wire()!=z:raise ValueError('canonical cover')
        return X
    def index(self,state):
        a,b=state;return b if self.mode==0 else a*self.r+b
    def weight(self,w,i,p):
        a=self.index(self.cocycle.state(w[:i]));b=self.index(self.cocycle.state(w[:p]));t={(q,k):t for q,k,t in self.changes}.get((a,b),self.default)
        return 1+self.s*(self.old.weight(w,i,p)-1)+t
