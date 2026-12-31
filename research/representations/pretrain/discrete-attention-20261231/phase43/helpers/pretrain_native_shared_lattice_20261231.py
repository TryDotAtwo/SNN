"""Shared integral response-lattice realization at exact block-Hankel
rank. Classical strong-Fatou/invariant-lattice construction specialized
to relative attention; portable signed integer operator, no sample fit.
"""
from fractions import Fraction as F
from collections import defaultdict
from math import gcd,lcm
from time import perf_counter
import pretrain_native_fresh_lexical_20261231 as L
import pretrain_native_relative_kernel_20261231 as W
import pretrain_native_rational_relative_20261231 as C
import pretrain_native_rational_relative_deploy_20261231 as R

def primitive(M):
    """Smallest positive rational projective scale per query making
    first-r weights AND prior counts integral/primitive. Integral
    common recurrence ⇒ all later scaled weights integral; same
    normalized kernel exactly. Scales returned separately for raw K."""
    if any(x.denominator!=1 for x in M.p):raise ValueError('integral recurrence required')
    S=[];V=[];P=[]
    for a,b in zip(M.initial,M.prior):
        Z=tuple(x for v in a for x in v)+b;d=lcm(*(x.denominator for x in Z));g=gcd(*(abs(int(x*d)) for x in Z))
        s=F(d,g);S.append(s)
        V.append(tuple(tuple(x*s for x in v) for v in a));P.append(tuple(x*s for x in b))
    N=R.Kernel(M.p,tuple(V),tuple(P));assert all(x.denominator==1 for a in N.initial for v in a for x in v)
    return N,tuple(S)

def egcd(a,b):
    """g>0, x*a+y*b=g, positive or negative b, exact."""
    A,B=abs(a),abs(b);x,u=1,0;y,v=0,1;ops=0
    while B:
        k,r=divmod(A,B);A,B=B,r;x,u=u,x-k*u;y,v=v,y-k*v;ops+=5
    return A,x if a>=0 else -x,y if b>=0 else -y,ops

class Basis:
    """Streaming column integer-echelon basis; unimodular insertion,
    not a rational independent-column subset that loses the lattice.
    Optional lower-pivot remainder reduction at finish.
    """
    def __init__(self,m,max_basis_records=None,max_ops=None):
        self.m=m;self.C=[];self.piv=[];self.max_basis_records=max_basis_records;self.max_ops=max_ops;self.ops=0
        self.insert_calls=0;self.nonmembers=0;self.gcd_steps=0;self.peak_bits=0;self.scan=0
    def charge(self,n):
        if self.max_ops is not None and self.ops+n>self.max_ops:raise L.Limit('lattice arithmetic cap')
        self.ops+=n
    def record(self,v):self.peak_bits=max(self.peak_bits,max((abs(x).bit_length() for x in v),default=0))
    def new(self,i,p,v):
        if self.max_basis_records is not None and (len(self.C)+1)*self.m>self.max_basis_records:raise L.Limit('lattice basis record cap')
        if v[p]<0:v=[-x for x in v];self.charge(self.m)
        self.C.insert(i,tuple(v));self.piv.insert(i,p);self.record(v)
    def insert(self,v):
        if len(v)!=self.m or any(type(x) is not int for x in v):raise ValueError('integer generator')
        self.insert_calls+=1;v=list(v);pos=0;changed=False
        for i,p in enumerate(self.piv):
            # If an earlier nonpivot row is nonzero, an independent
            # generator with an earlier pivot enters before current.
            for j in range(pos,p):
                self.scan+=1
                if v[j]:self.new(i,j,v);self.nonmembers+=1;return True
            self.scan+=1;b=v[p]
            if b:
                A=self.C[i];a=A[p];q,r=divmod(b,a);self.charge(1)
                if not r:
                    self.charge(2*self.m);v=[x-q*y for x,y in zip(v,A)]
                else:
                    g,x,y,ops=egcd(a,b);self.charge(ops+6*self.m+2);self.gcd_steps+=1
                    u=tuple(x*i0+y*j0 for i0,j0 in zip(A,v));v=[(-b//g)*i0+(a//g)*j0 for i0,j0 in zip(A,v)]
                    if u[p]!=g or v[p]:raise ArithmeticError('unimodular gcd elimination')
                    self.C[i]=u;self.record(u);changed=True
                self.record(v)
            pos=p+1
        for j in range(pos,self.m):
            self.scan+=1
            if v[j]:self.new(len(self.C),j,v);self.nonmembers+=1;return True
        if changed:self.nonmembers+=1
        return changed
    def reduce(self):
        # Reduce earlier columns' entries at later pivot rows modulo
        # those positive pivots, preserving every earlier pivot.
        for i in range(len(self.C)):
            a=list(self.C[i])
            for j in range(i+1,len(self.C)):
                p=self.piv[j];b=self.C[j];q=a[p]//b[p];self.charge(1)
                if q:self.charge(2*self.m);a=[x-q*y for x,y in zip(a,b)]
            self.C[i]=tuple(a);self.record(a)
    def coords(self,v):
        x=list(v);c=[]
        for B,p in zip(self.C,self.piv):
            q,r=divmod(x[p],B[p]);self.charge(1)
            if r:raise ValueError('entity outside generated lattice')
            c.append(q)
            if q:self.charge(2*self.m);x=[a-q*b for a,b in zip(x,B)]
        if any(x):raise ValueError('entity outside generated rational span')
        return tuple(c)
    def report(self):return dict(rank=len(self.C),ambient=self.m,basis_records=self.m*len(self.C),
                                 integer_core_ops=self.ops,insert_calls=self.insert_calls,strict_lattice_births=self.nonmembers,
                                 gcd_column_updates=self.gcd_steps,pivot_scan=self.scan,peak_entry_bits=self.peak_bits,pivot_rows=tuple(self.piv))

def signed_row(v,n):
    D=defaultdict(int)
    for i,w in v:
        if type(i) is not int or not 0<=i<n or type(w) is not int:raise ValueError('integer coordinate')
        D[i]+=w
    return tuple(sorted((i,w) for i,w in D.items() if w))
class Model:
    def __init__(self,p,P,U,R0,prior):
        self.p=tuple(p);self.r=len(p)-1;self.n=len(P)
        if self.r<0 or self.p[-1]!=1 or any(type(x) is not int for x in p):raise ValueError('integer recurrence')
        self.P=tuple(signed_row(v,self.n) for v in P);self.U=tuple(signed_row(v,self.n) for v in U);self.R=tuple(signed_row(v,self.n) for v in R0)
        self.prior=tuple(tuple(v) for v in prior);self.K=len(U);self.Q=len(R0)
        if not self.K or not self.Q or len(self.prior)!=self.Q or not self.prior[0] or any(len(v)!=len(self.prior[0]) or any(type(x) is not int or x<=0 for x in v) for v in self.prior):raise ValueError('prior/domains')
        self.A=len(self.prior[0])
    def check(self,k,y):
        if k is None:
            if y is not None:raise ValueError('empty tick')
        elif type(k) is not int or not 0<=k<self.K or type(y) is not int or not 0<=y<self.A:raise ValueError('event')
    def query(self,q):
        if type(q) is not int or not 0<=q<self.Q:raise ValueError('query')
    def dense(self,u):
        v=[0]*self.n
        for i,w in u:v[i]=w
        return tuple(v)
    def advance(self,v):
        z=[0]*self.n;ops=0
        for i,x in enumerate(v):
            if x:
                for j,w in self.P[i]:z[j]+=x*w;ops+=2
        return tuple(z),ops
    def validate_recurrence(self):
        """p(A)u=0 exactly for every write suffices for reachable width.
        Does NOT establish arbitrary signed output nonnegativity."""
        ops=0
        for u in self.U:
            x=self.dense(u);z=[0]*self.n
            for j,a in enumerate(self.p):
                if a:
                    for h,w in enumerate(x):z[h]+=a*w;ops+=2
                if j<self.r:x,b=self.advance(x);ops+=b
            if any(z):raise ValueError('unverified compiled recurrence')
        return ops

def compile_lattice(M,max_basis_records=None,max_generator_records=None,max_ops=None,read_order=None,reduce=True):
    t=perf_counter();N,S=primitive(M);r=N.r;m=N.Q*r;p=tuple(map(int,N.p));B=Basis(m,max_basis_records,max_ops)
    order=tuple(range(N.Q)) if read_order is None else tuple(read_order)
    if len(order)!=N.Q or set(order)!=set(range(N.Q)):raise ValueError('query permutation')
    # Read-first coordinates prioritize current-query rows as pivots,
    # then each future offset. Known exact read order, not target scores.
    layout=tuple((q,j) for j in range(r) for q in order);at={x:i for i,x in enumerate(layout)}
    def b(k):return tuple(int(N.initial[q][k][j]) for q,j in layout)
    def shift(v):
        z=[0]*m;ops=0
        for q in order:
            for j in range(r-1):z[at[q,j]]=v[at[q,j+1]]
            if r:
                u=0
                for j,a in enumerate(p[:-1]):
                    if a:u-=a*v[at[q,j]];ops+=2
                z[at[q,r-1]]=u
        B.charge(ops);return tuple(z)
    # Stream generators if layer storage cap precludes early-stop
    # proof. No need to materialize whole Q*r by K*r matrix.
    layered=max_generator_records is None or N.K*m<=max_generator_records
    if not layered and max_generator_records is not None and m>max_generator_records:raise L.Limit('lattice generator cap')
    layers=0;early=False
    if layered:
        V=[b(k) for k in range(N.K)]
        for d in range(r):
            changes=False
            for v in V:changes|=B.insert(v)
            layers=d+1
            # A whole next lag layer adds no vectors to Z-lattice.
            # S maps every earlier generator into current lattice ⇒
            # invariant exactly. Rank stabilization alone insufficient.
            if not changes and d>0:early=True;break
            if d+1<r:V=[shift(v) for v in V]
    else:
        for k in range(N.K):
            v=b(k)
            for d in range(r):
                B.insert(v)
                if d+1<r:v=shift(v)
        layers=r
    if reduce:B.reduce()
    n=len(B.C)
    P=tuple(tuple((i,w) for i,w in enumerate(B.coords(shift(v))) if w) for v in B.C)
    U=tuple(tuple((i,w) for i,w in enumerate(B.coords(b(k))) if w) for k in range(N.K))
    R0=tuple(tuple((i,v[at[q,0]]) for i,v in enumerate(B.C) if r and v[at[q,0]]) for q in range(N.Q))
    Z=Model(p,P,U,R0,tuple(tuple(map(int,v)) for v in N.prior))
    # Integer coordinate solves certify SB=BA and b=BU. Rank h because
    # first r observable rows separate every shift span column.
    meta=B.report()|dict(common_recurrence_degree=r,companion_dimension=m,integer_minimal_rank=n,
                          generator_mode='layered' if layered else 'stream',generated_layers=layers,early_invariant=early,
                          generator_records_upper=(N.K*m if layered else m),transition_terms=sum(map(len,P)),
                          write_terms=sum(map(len,U)),read_terms=sum(map(len,R0)),projective_scales=S,
                          seconds=perf_counter()-t)
    cert=dict(columns=tuple(B.C),layout=layout,scales=S,primitive=N)
    return Z,meta,cert

def zig(x):return 2*x if x>=0 else -2*x-1
def unzig(x):return -(x+1)//2 if x&1 else x//2
def pack(M):
    # Signed coefficients with literal sparse/dense integer encoding.
    # Projective scale proof separate; this model is exact normalized law.
    v=lambda V:tuple(tuple((i,zig(x)) for i,x in r) for r in V)
    P=tuple(tuple((i,x) for i,x in enumerate(r)) for r in M.prior)
    return b'RLC1'+b''.join(W.uint(x) for x in (M.n,M.K,M.Q,M.A,M.r))+b''.join(W.uint(zig(x)) for x in M.p[:-1])+W.pack_table(v(M.P),M.n)+W.pack_table(v(M.U),M.n)+W.pack_table(v(M.R),M.n)+W.pack_table(P,M.A)
def unpack(w):
    r=W.Reader(w)
    if r.get(4)!=b'RLC1':raise ValueError('lattice wire')
    n,K,Q,A,d=(r.u() for _ in range(5));p=tuple(unzig(r.u()) for i in range(d))+(1,)
    f=lambda N:tuple(tuple((i,unzig(x)) for i,x in v) for v in W.read_table(r,N,n))
    P=f(n);U=f(K);R0=f(Q);Q0=W.read_table(r,Q,A)
    if any(len(v)!=A for v in Q0):raise ValueError('prior')
    M=Model(p,P,U,R0,tuple(tuple(x for i,x in v) for v in Q0))
    if r.i!=len(w) or pack(M)!=w:raise ValueError('noncanonical lattice wire')
    M.validate_recurrence();return M
