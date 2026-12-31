"""Portable finite latent-interface list factors. Integer potentials,
not individually normalized; normalized conditional forest law uses
its exact joint partition. Same operator may serve any finite arity.
"""
from dataclasses import dataclass
from itertools import product
from fractions import Fraction as F
from latent_capture_factor import uv, cap, Refused, Work
from latent_symbolic_factor import Decode, Table
from latent_projective_graph import Graph
def rowwire(V):
    V=tuple(V);L=tuple((i,v)for i,v in enumerate(V)if v)
    if any(type(v)!=int or v<0 for v in V):raise ValueError("integer potentials")
    B=[b'\x00'+b''.join(map(uv,V)),b'\x01'+uv(len(L))+b''.join(uv(i)+uv(v)for i,v in L)]
    P=tuple(sorted(set(V)));n=(len(P)-1).bit_length()
    if P:
        p={v:i for i,v in enumerate(P)};z=0
        for v in reversed(V):z=(z<<n)|p[v]
        B.append(b'\x02'+uv(len(P))+b''.join(map(uv,P))+z.to_bytes((n*len(V)+7)//8,'little'))
    return min(B,key=lambda w:(len(w),w))
def readrow(D,n):
    k=D.byte()
    if k==0:return tuple(D.u()for _ in range(n))
    if k==2:
        P=tuple(D.u()for _ in range(D.count()))
        if not P or P!=tuple(sorted(set(P))):raise ValueError("type palette")
        a=(len(P)-1).bit_length();z=0
        for j in range((a*n+7)//8):z|=D.byte()<<(8*j)
        V=tuple(P[(z>>(a*i))&((1<<a)-1)]for i in range(n))
        if z>>(a*n):raise ValueError("type padding")
        return V
    if k!=1:raise ValueError("type row")
    V=[0]*n;l=-1
    for _ in range(D.count()):
        i,v=D.u(),D.u()
        if not l<i<n or not v:raise ValueError("type support")
        V[i]=v;l=i
    return tuple(V)
@dataclass(frozen=True)
class Shape:
    k:int
    d:int
    arity:tuple
    def __post_init__(self):
        object.__setattr__(self,'arity',tuple(self.arity))
        if any(type(x)!=int or x<1 for x in (self.k,self.d)) or not self.arity or any(type(a)!=int or a<0 for a in self.arity):raise ValueError("type bank shape")
    @property
    def widths(self):return (self.k,self.d)+(self.k*self.d,)*self.d+(self.d,)*(len(self.arity)*self.k)
    def header(self):return b'TYP1'+uv(self.k)+uv(self.d)+uv(len(self.arity))+b''.join(map(uv,self.arity))
    def rows(self,R):
        R=tuple(tuple(v)for v in R)
        if tuple(map(len,R))!=self.widths:raise ValueError("type potential shape")
        return R
    def start(self,r,t):return 2+self.d+r*self.k+t
    def wire(self,R):
        R=self.rows(R)
        if not any(R[0]):raise ValueError("root type support")
        return self.header()+b''.join(rowwire(v)for v in R)
    @classmethod
    def read(cls,w):
        if w[:4]!=b'TYP1':raise ValueError("type bank wire")
        D=Decode(w,4);k,d=D.count(),D.count();S=cls(k,d,tuple(D.u()for _ in range(D.count())))
        R=tuple(readrow(D,n)for n in S.widths)
        if D.i!=len(w)or S.wire(R)!=w:raise ValueError("canonical type bank")
        return S,R
class Nat:
    zero=0;one=1
    @staticmethod
    def add(a,b):return a+b
    @staticmethod
    def mul(a,b):return a*b
    @staticmethod
    def sum(V):return sum(V)
class Bank:
    def __init__(self,shape,S,rows,*,max_mul=None,max_cache=None):
        self.shape=shape;self.S=S;self.R=shape.rows(rows)
        self.mcap=cap(max_mul);self.ccap=cap(max_cache);self.muls=self.sums=self.hits=self.folds=0;self.memo={}
        k,d=shape.k,shape.d;zero=S.zero
        self.trans=tuple(tuple((i//d,i%d,v)for i,v in enumerate(R)if v!=zero)for R in self.R[2:2+d])
        self.start=tuple(tuple(tuple((q,v)for q,v in enumerate(self.R[shape.start(r,t)])if v!=zero)for t in range(k))for r in range(len(shape.arity)))
    def mul(self,a,b):
        if self.mcap is not None and self.muls>=self.mcap:raise Refused("type contraction multiply cap")
        self.muls+=1;return self.S.mul(a,b)
    def sum(self,V):
        V=tuple(V);self.sums+=max(0,len(V)-1);return self.S.sum(V)
    def fold(self,r,C):
        C=tuple(tuple(v)for v in C);sh=self.shape;S=self.S
        if not 0<=r<len(sh.arity)or len(C)!=sh.arity[r]or any(len(v)!=sh.k for v in C):raise ValueError("typed child arity")
        z=r,C
        if z in self.memo:self.hits+=1;return self.memo[z]
        h=self.R[1]
        for v in reversed(C):
            h=tuple(self.sum(self.mul(w,self.mul(v[u],h[j]))for u,j,w in R if v[u]!=S.zero and h[j]!=S.zero)for R in self.trans)
        V=tuple(self.sum(self.mul(w,h[j])for j,w in R if h[j]!=S.zero)for R in self.start[r]);self.folds+=1
        if self.ccap is None or len(self.memo)<self.ccap:self.memo[z]=V
        return V
    def root(self,V):return self.sum(self.mul(a,b)for a,b in zip(self.R[0],V)if a!=self.S.zero and b!=self.S.zero)
    def report(self):return dict(fold_calls=self.folds,fold_cache_hits=self.hits,fold_cache_records=len(self.memo),scalar_mul=self.muls,scalar_add_proxy=self.sums)
def primitive_rows(shape,C,options):
    """One tied primitive per coefficient, all offered nonzero support.
    Each option is one complete physical row, not separately chosen cells."""
    O=tuple(tuple(tuple(v)for v in R)for R in options)
    if len(O)!=len(shape.widths)or any(not R or any(len(v)!=n or any(type(x)!=int or x<0 for x in v)for v in R)for n,R in zip(shape.widths,O))or any(not any(v)for v in O[0]):raise ValueError("row menu")
    V=[]
    for g,R in enumerate(O):
        n=shape.widths[g];v=[]
        for j in range(n):
            a=tuple(x[j]for x in R)
            v.append(C.const(a[0])if all(x==a[0]for x in a)else C.var((g,j)))
        V.append(tuple(v))
    return O,tuple(V)
def weights(C,O,d):return {(g,j):O[g][d[g]][j]for g,j in C.vars}
def tensor(shape,R,r,max_entries=None):
    """Explicit full child-type tensor, exact strong direct fallback.
    Forecast enumerated entries prior to expansion; no claim on all formats."""
    R=shape.rows(R);cap(max_entries);n=shape.k**(shape.arity[r]+1)
    if max_entries is not None and n>max_entries:raise Refused("explicit type tensor entries")
    B=Bank(shape,Nat,R);D={}
    for x in product(range(shape.k),repeat=shape.arity[r]):
        V=B.fold(r,tuple(tuple(int(i==u)for i in range(shape.k))for u in x))
        for t,v in enumerate(V):D[t,x]=v
    return D,B.report()
def tensorwire(shape,R,cap_entries=None):
    """Actual table alternative: per-rule flat canonical integer row,
    dictionary-compressed rule rows too. Both include shape and root."""
    S=bytearray(b'TYD1'+shape.header()[4:]+rowwire(R[0]));L=[]
    for r,a in enumerate(shape.arity):
        D,_=tensor(shape,R,r,cap_entries)
        L.append(rowwire(tuple(D[t,x]for t in range(shape.k)for x in product(range(shape.k),repeat=a))))
    direct=bytes(S)+b'\x00'+b''.join(L)
    pool=tuple(sorted(set(L)));idx={v:i for i,v in enumerate(pool)}
    pooled=bytes(S)+b'\x01'+uv(len(pool))+b''.join(uv(len(v))+v for v in pool)+b''.join(uv(idx[v])for v in L)
    return min((direct,pooled),key=lambda w:(len(w),w))
def graph_fold(B,r,C,slots=None,work=None,retain=()):
    """General projective provider, parent logical1, child slots 2..,
    internal automaton state auxiliary. slots[j] chooses shared physical
    type ID for slot j; child evidence multiplied once per supplied C[j].
    Same sampled child evidence must already be jointly intersected, then
    supplied once (other alias occurrences use the all-one vector).
    Retained names optionally expose active joint type state for future use.
    """
    A=B.S;sh=B.shape;k,d=sh.k,sh.d;C=tuple(C);m=len(C)
    if m!=sh.arity[r]or any(len(v)!=k for v in C):raise ValueError("graph child arity")
    slots=tuple(range(m))if slots is None else tuple(slots)
    if len(slots)!=m or any(type(i)!=int or i<0 for i in slots):raise ValueError("alias slots")
    W=Work()if work is None else work
    V={s:i+2 for i,s in enumerate(sorted(set(slots)))};qs=tuple(range(2+len(V),3+len(V)+m));Fs=[]
    def f(scope,rows):
        Z=tuple(sorted(scope));order=tuple(scope.index(i)for i in Z)
        Fs.append(Table.make(A,Z,{tuple(x[i]for i in order):w for x,w in rows}))
    f((1,qs[0]),(((t,q),w)for t,R in enumerate(B.start[r])for q,w in R))
    for i,u in enumerate(slots):
        v=V[u];f((qs[i],v,qs[i+1]),(((q,t,j),w)for q,R in enumerate(B.trans)for t,j,w in R))
        f((v,),(((t,),w)for t,w in enumerate(C[i])))
    f((qs[-1],),(((j,),w)for j,w in enumerate(B.R[1])))
    live={1:1}
    for s in retain:
        if s not in V:raise ValueError("retained slot")
        live[2+s]=V[s]
    G=Graph.create(A,live,Fs,A.one,W)
    if G is None:return (A.zero,)*k,None
    M=G.event_marginal((1,),W);D=dict(M.rows);return tuple(D.get((t,),A.zero)for t in range(k)),G

def readtensor(w):
    if w[:4]!=b'TYD1':raise ValueError("type tensor wire")
    D=Decode(w,4);sh=Shape(D.count(),D.count(),tuple(D.u()for _ in range(D.count())));root=readrow(D,sh.k);tag=D.byte();V=[]
    if tag==0:
        V=[readrow(D,sh.k**(a+1))for a in sh.arity]
    elif tag==1:
        L=[]
        for _ in range(D.count()):
            n=D.count();b=bytes(D.byte()for _ in range(n));L.append(b)
        if L!=sorted(set(L)):raise ValueError("type table dictionary")
        for a in sh.arity:
            j=D.u();d=Decode(L[j],0);v=readrow(d,sh.k**(a+1))
            if d.i!=len(L[j])or rowwire(v)!=L[j]:raise ValueError("type table row")
            V.append(v)
    else:raise ValueError("type table encoding")
    if D.i!=len(w)or not any(root):raise ValueError("type tensor frame")
    return sh,root,tuple(V)
class Direct:
    def __init__(self,shape,root,tables,S=Nat,max_mul=None):
        self.shape=shape;self.S=S;self.R=(tuple(root),);self.V=tuple(tuple(v)for v in tables)
        if len(self.V)!=len(shape.arity)or any(len(v)!=shape.k**(a+1)for v,a in zip(self.V,shape.arity))or len(root)!=shape.k:raise ValueError("direct tensor")
        self.muls=self.sums=self.folds=self.hits=0;self.memo={};self.cap=cap(max_mul)
    def mul(self,a,b):
        if self.cap is not None and self.muls>=self.cap:raise Refused("direct type multiply cap")
        self.muls+=1;return self.S.mul(a,b)
    def sum(self,V):
        V=tuple(V);self.sums+=max(0,len(V)-1);return self.S.sum(V)
    def fold(self,r,C):
        sh=self.shape;S=self.S;m=sh.arity[r];k=sh.k
        if len(C)!=m or any(len(v)!=k for v in C):raise ValueError("direct child arity")
        key=r,tuple(tuple(v)for v in C)
        if key in self.memo:self.hits+=1;return self.memo[key]
        X=[]
        for j,x in enumerate(product(range(k),repeat=m)):
            z=S.one
            for v,i in zip(C,x):
                if v[i]==S.zero:z=S.zero;break
                z=self.mul(z,v[i])
            if z!=S.zero:X.append((j,z))
        n=k**m;self.folds+=1
        V=tuple(self.sum(self.mul(self.V[r][t*n+j],z)for j,z in X if self.V[r][t*n+j]!=S.zero)for t in range(k));self.memo[key]=V;return V
    def root(self,V):return self.sum(self.mul(a,b)for a,b in zip(self.R[0],V)if a!=self.S.zero and b!=self.S.zero)
    def report(self):return dict(fold_calls=self.folds,fold_cache_hits=self.hits,fold_cache_records=len(self.memo),scalar_mul=self.muls,scalar_add_proxy=self.sums)
