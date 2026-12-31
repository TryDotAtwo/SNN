"""Exact dynamic attention measure programs and finite-query row quotient.
Same unnormalized vector semantics for all backends. Arbitrary positive
rational character queries on declared Z^d; finite Q backend is restricted
to its declared query/key domain; no silent widening or hidden replay.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter,defaultdict
from math import prod
from time import perf_counter
import pretrain_native_attention_tensor_20261231 as T

def zero(m):return (F(0),)*m
def identity(m):return (F(1),)+(F(0),)*(m-1)
def add_term(D,k,v,L):
    if not any(v):return
    z=T.vadd(D[k],v,L) if k in D else v
    if any(z):D[k]=z
    else:D.pop(k,None)

@dataclass(frozen=True)
class Node:
    kind:str
    arg:tuple
    bound:int
    axis:tuple
    exp:tuple

class Arena:
    """Immutable commutative Laurent-polynomial expression DAG. Product
    uses dual-number moment algebra: additive token values and product
    weights. Arbitrary correlated joint moment leaves also allowed."""
    def __init__(self,d,m):
        if d<0 or m<1:raise ValueError('dimension')
        self.d=d;self.m=m;self.nodes=[];self.ids={}
    def _new(self,kind,arg,bound,axis,exp):
        k=kind,arg
        if k not in self.ids:
            self.ids[k]=len(self.nodes);self.nodes.append(Node(kind,arg,bound,axis,exp))
        return self.ids[k]
    def literal(self,D):
        q=tuple(sorted((tuple(k),T.vec(v)) for k,v in D.items() if any(v)))
        if any(len(k)!=self.d or len(v)!=self.m or any(type(x) is not int for x in k) for k,v in q):raise ValueError('literal shape')
        return self._new('literal',q,len(q),tuple(len({k[i] for k,v in q}) for i in range(self.d)),
                         tuple(max((abs(k[i]) for k,v in q),default=0) for i in range(self.d)))
    def point(self,k,v):return self.literal({tuple(k):tuple(v)})
    def sum(self,terms):
        D=defaultdict(F)
        for i,v in terms:
            if not 0<=i<len(self.nodes):raise ValueError('node')
            D[i]+=T.f(v)
        arg=tuple(sorted((i,v) for i,v in D.items() if v and self.nodes[i].bound))
        if not arg:return self.literal({})
        if len(arg)==1 and arg[0][1]==1:return arg[0][0]
        N=[self.nodes[i] for i,v in arg]
        a=tuple(sum(x.axis[j] for x in N) for j in range(self.d))
        e=tuple(max(x.exp[j] for x in N) for j in range(self.d))
        return self._new('sum',arg,min(sum(x.bound for x in N),prod(a)),a,e)
    def product(self,children):
        arg=tuple(sorted(children))
        if not arg:return self.point((0,)*self.d,identity(self.m))
        if any(not 0<=i<len(self.nodes) for i in arg):raise ValueError('node')
        N=[self.nodes[i] for i in arg]
        if any(not x.bound for x in N):return self.literal({})
        if len(arg)==1:return arg[0]
        e=tuple(sum(x.exp[j] for x in N) for j in range(self.d))
        a=tuple(min(prod(x.axis[j] for x in N),2*e[j]+1) for j in range(self.d))
        return self._new('product',arg,min(prod(x.bound for x in N),prod(a)),a,e)
    def separable(self,axes,v):
        axes=tuple(axes);v=T.vec(v)
        if len(axes)!=self.d or len(v)!=self.m:raise ValueError('separable')
        children=[self.point((0,)*self.d,v)]
        for j,a in enumerate(axes):
            D={}
            for k,w in a.items():
                z=[0]*self.d;z[j]=k;D[tuple(z)]=(T.f(w),)+(F(0),)*(self.m-1)
            children.append(self.literal(D))
        return self.product(children)
    def traverse(self,roots):
        seen=set();stack=list(roots)
        while stack:
            i=stack.pop()
            if i in seen:continue
            seen.add(i);N=self.nodes[i]
            if N.kind=='sum':stack.extend(j for j,w in N.arg)
            elif N.kind=='product':stack.extend(N.arg)
        return tuple(sorted(seen))
    def metadata(self,roots):
        ids=self.traverse(roots);entries=0;bits=0
        for i in ids:
            N=self.nodes[i]
            if N.kind=='literal':
                entries+=len(N.arg)
                for k,v in N.arg:bits+=sum(abs(a).bit_length()+1 for a in k)+sum(T.bit(x) for x in v)
            elif N.kind=='sum':entries+=len(N.arg);bits+=sum(T.bit(x) for j,x in N.arg)
            else:entries+=len(N.arg)
        return dict(nodes=len(ids),terms_and_edges=entries,rational_and_exponent_bits=bits)
    def evaluate(self,i,x,L,memo=None,powers=None):
        memo={} if memo is None else memo;W=T.Powers(x,L) if powers is None else powers
        if i in memo:return memo[i]
        N=self.nodes[i];L.visit()
        if N.kind=='literal':
            z=zero(self.m)
            for k,v in N.arg:z=T.vadd(z,T.vscale(v,W.key(k),L),L)
        elif N.kind=='sum':
            z=zero(self.m)
            for j,c in N.arg:z=T.vadd(z,T.vscale(self.evaluate(j,x,L,memo,W),c,L),L)
        else:
            z=identity(self.m)
            for j in N.arg:z=T.moment_mul(z,self.evaluate(j,x,L,memo,W),L)
        memo[i]=z;return z
    def expand(self,i,L,max_terms=None,max_pairs=None,memo=None):
        memo={} if memo is None else memo;work=[0]
        def check(D):
            if max_terms is not None and len(D)>max_terms:raise T.Limit('expanded term cap')
        def rec(i):
            if i in memo:return memo[i]
            N=self.nodes[i];L.visit()
            if N.kind=='literal':D=dict(N.arg);check(D)
            elif N.kind=='sum':
                D={}
                for j,c in N.arg:
                    for k,v in rec(j).items():add_term(D,k,T.vscale(v,c,L),L);check(D)
            else:
                D={(0,)*self.d:identity(self.m)}
                for j in N.arg:
                    H=rec(j);G={};work[0]+=len(D)*len(H)
                    if max_pairs is not None and work[0]>max_pairs:raise T.Limit('convolution pair cap')
                    for k,v in D.items():
                        for a,w in H.items():add_term(G,tuple(x+y for x,y in zip(k,a)),T.moment_mul(v,w,L),L);check(G)
                    D=G
            memo[i]=D;return D
        return rec(i)
    def compile_tt(self,i,L,max_records=None,memo=None):
        memo={} if memo is None else memo
        def rec(i):
            if i in memo:return memo[i]
            N=self.nodes[i];L.visit()
            if N.kind=='literal':z=T.TT.from_dict(self.d,self.m,dict(N.arg),L)
            elif N.kind=='sum':
                z=T.TT.empty(self.d,self.m,L)
                for j,c in N.arg:z=z.add(rec(j).scale(c,L),L)
            else:
                z=rec(N.arg[0])
                for j in N.arg[1:]:z=z.convolve(rec(j),L)
            if max_records is not None and z.records()>max_records:raise T.Limit('TT retained record cap')
            memo[i]=z;return z
        return rec(i)
    def eval_upper(self,roots):
        """Conservative rational operation bound per shared-memo query:
        no repeated-power-cache credit, includes actual exponent lengths."""
        z=0
        for i in self.traverse(roots):
            N=self.nodes[i]
            if N.kind=='literal':
                for k,v in N.arg:z+=self.d+sum(2*abs(a).bit_length()+int(a<0) for a in k)+2*self.m
            elif N.kind=='sum':z+=2*self.m*len(N.arg)
            else:z+=(1+3*(self.m-1))*len(N.arg)
        return z
    def expansion_upper(self,roots):
        z=0;peak=0
        for i in self.traverse(roots):
            N=self.nodes[i]
            if N.kind=='sum':
                z+=2*self.m*sum(self.nodes[j].bound for j,c in N.arg)
                peak=max(peak,sum(self.nodes[j].bound for j,c in N.arg))
            elif N.kind=='product':
                r=1
                for j in N.arg:
                    n=self.nodes[j].bound;z+=(1+4*(self.m-1)+self.m)*r*n;peak=max(peak,r*n);r*=n
            peak=max(peak,N.bound)
        return z,peak

class Circuit:
    def __init__(self,A,initial,L):
        self.A=A;self.L=L;self.active={}
        self.edit(initial,F(1))
    def edit(self,i,scale):
        z=self.L.add(self.active.get(i,F(0)),T.f(scale))
        if z:self.active[i]=z
        else:self.active.pop(i,None)
    def query(self,x):
        z=zero(self.A.m);memo={};W=T.Powers(x,self.L)
        for i,c in self.active.items():z=T.vadd(z,T.vscale(self.A.evaluate(i,x,self.L,memo,W),c,self.L),self.L)
        return z
    def shape(self):
        return dict(active=len(self.active),**self.A.metadata(self.active))

class Dictionary:
    def __init__(self,A,initial,L,max_terms=None,max_pairs=None,reuse=()):
        self.A=A;self.L=L;self.D={};self.cache={};self.reuse=set(reuse);self.max_terms=max_terms;self.max_pairs=max_pairs
        self.edit(initial,F(1))
    def edit(self,i,scale):
        b=self.cache.get(i)
        if b is None:
            b=self.A.expand(i,self.L,self.max_terms,self.max_pairs)
            if i in self.reuse:self.cache[i]=b
        # Transactional semantic update if cap fails.
        patch={};n=len(self.D)
        for k,v in b.items():
            before=self.D.get(k,zero(self.A.m))
            after=T.vadd(before,T.vscale(v,T.f(scale),self.L),self.L)
            n+=int(any(after))-int(k in self.D);patch[k]=after
        if self.max_terms is not None and n>self.max_terms:raise T.Limit('dictionary state term cap')
        for k,v in patch.items():
            if any(v):self.D[k]=v
            else:self.D.pop(k,None)
        self.L.visit(len(patch))
    def query(self,x):
        z=zero(self.A.m);W=T.Powers(x,self.L)
        for k,v in self.D.items():z=T.vadd(z,T.vscale(v,W.key(k),self.L),self.L)
        return z
    def shape(self):
        return dict(terms=len(self.D),coefficient_records=sum(sum(bool(x) for x in v) for v in self.D.values()),
                    coefficient_bits=sum(sum(T.bit(x) for x in v) for v in self.D.values()),key_coordinates=len(self.D)*self.A.d,
                    cache_terms=sum(map(len,self.cache.values())))

class Train:
    def __init__(self,A,initial,L,max_records=None,reuse=(),prepared=None):
        self.A=A;self.L=L;self.cache=dict(prepared or {});self.reuse=set(reuse);self.max_records=max_records
        self.T=T.TT.empty(A.d,A.m,L);self.edit(initial,F(1))
    def edit(self,i,scale):
        b=self.cache.get(i)
        if b is None:
            b=self.A.compile_tt(i,self.L,self.max_records)
            if i in self.reuse:self.cache[i]=b
        b1=b.scale(scale,self.L)
        if b1.zero:return
        z=b1 if self.T.zero else self.T.add(b1,self.L,reduce=False).reduce(self.L)
        if self.max_records is not None and z.records()>self.max_records:raise T.Limit('TT state record cap')
        self.T=z
    def query(self,x):return self.T.evaluate(x,self.L)
    def shape(self):return self.T.shape()|dict(cache_records=sum(q.records() for q in self.cache.values()))

def visible_representatives(Q,K):
    """Exact structural duplicate columns: coordinates identically neutral
    over all admissible query characters cannot distinguish keys."""
    axes=tuple(i for i in range(len(Q[0])) if any(q[i]!=1 for q in Q));D={}
    for k in sorted(K):D.setdefault(tuple(k[i] for i in axes),k)
    return tuple(D.values())

class FinitePlan:
    """Exact finite character domain. If K is declared, restrict all future
    coefficient support to K and retain rank(A_QK) moment evaluations at
    actual independent queries. Otherwise distinct query characters form
    a full evaluation algebra for arbitrary Laurent support."""
    def __init__(self,Q,K,L,max_records=None):
        Q=tuple(dict.fromkeys(T.vec(x) for x in Q))
        if not Q or any(len(x)!=len(Q[0]) or any(v<=0 for v in x) for x in Q):raise ValueError('finite query domain')
        self.Q=Q;self.d=len(Q[0]);self.K=None if K is None else frozenset(tuple(k) for k in K)
        if self.K is None:
            self.basis=Q;self.C={x:{i:F(1)} for i,x in enumerate(Q)};self.rank=len(Q);self.matrix_records=0;self.columns=None
            return
        K=tuple(sorted(self.K))
        if any(len(k)!=self.d or any(type(v) is not int for v in k) for k in K):raise ValueError('finite key domain')
        K=visible_representatives(Q,K);self.columns=len(K)
        if max_records is not None and len(Q)*len(K)>max_records:raise T.Limit('finite evaluation matrix cap')
        D={}
        for i,x in enumerate(Q):
            W=T.Powers(x,L)
            for j,k in enumerate(K):D[i,j]=W.key(k)
        B=T.Mat.make(len(Q),len(K),D,L);self.matrix_records=B.nnz
        A,E,I=T.rank_factor(B,L);r=A.m;self.rank=r;self.basis=tuple(Q[i] for i in I);self.C={}
        # Selected row coordinates in the normalized echelon basis form
        # nonsingular lower-triangular matrix H. Solve cH=A[q,:].
        H=[[A.D.get((i,j),F(0)) for j in range(r)] for i in I]
        assert all(H[i][i] and all(not H[i][j] for j in range(i+1,r)) for i in range(r))
        for i,x in enumerate(Q):
            c=[F(0)]*r
            for j in range(r-1,-1,-1):
                z=A.D.get((i,j),F(0))
                for k in range(j+1,r):
                    if c[k] and H[k][j]:z=L.sub(z,L.mul(c[k],H[k][j]))
                c[j]=L.div(z,H[j][j]) if z else F(0)
            self.C[x]={k:v for k,v in enumerate(c) if v}
        if max_records is not None and sum(map(len,self.C.values()))>max_records:raise T.Limit('finite reconstruction cap')
    def shape(self):
        return dict(rank=self.rank,queries=len(self.Q),keys=None if self.K is None else len(self.K),used_key_columns=self.columns,
                    reconstruction_records=sum(map(len,self.C.values())),reconstruction_bits=sum(T.bit(x) for r in self.C.values() for x in r.values()),
                    basis_coordinates=self.rank*self.d)

class Finite:
    def __init__(self,A,initial,L,plan,admitted=(),max_terms=None,reuse=()):
        if A.d!=plan.d:raise ValueError('finite plan dimension')
        self.A=A;self.L=L;self.plan=plan;self.admitted=set(admitted);self.max_terms=max_terms;self.reuse=set(reuse);self.cache={}
        self.state=[zero(A.m) for _ in range(plan.rank)];self.edit(initial,F(1))
    def verify(self,i):
        if self.plan.K is None or i in self.admitted:return
        D=self.A.expand(i,self.L,self.max_terms)
        if not set(D)<=self.plan.K:raise ValueError('block outside declared key domain')
        self.admitted.add(i)
    def edit(self,i,scale):
        self.verify(i);b=self.cache.get(i)
        if b is None:
            b=tuple(self.A.evaluate(i,x,self.L) for x in self.plan.basis)
            if i in self.reuse:self.cache[i]=b
        self.state=[T.vadd(v,T.vscale(w,T.f(scale),self.L),self.L) for v,w in zip(self.state,b)]
    def query(self,x):
        x=T.vec(x)
        if x not in self.plan.C:raise ValueError('query outside declared finite domain; no lost-coordinate replay')
        C=self.plan.C[x]
        if len(C)==1:
            i,c=next(iter(C.items()))
            if c==1:return self.state[i]
        z=zero(self.A.m)
        for i,c in C.items():z=T.vadd(z,T.vscale(self.state[i],c,self.L),self.L)
        return z
    def shape(self):
        return self.plan.shape()|dict(moment_records=self.plan.rank*self.A.m,moment_bits=sum(T.bit(v) for r in self.state for v in r),
                                     cached_moment_records=sum(len(r)*self.A.m for r in self.cache.values()),admitted_blocks=len(self.admitted))
