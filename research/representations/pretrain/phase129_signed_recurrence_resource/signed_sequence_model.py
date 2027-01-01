"""SQA1: complete finite signed projective operation bank / full raw law.

Actual old DGR/DPR or strongest static ICP1 CP stored once. All
operation, state grid, factor/categorical readout and gate bytes paid.
Projective grid rounding is DEFINED model arithmetic, not a hidden
approximation of a different exact model. No output cursor, no gold.
Raw byte operations are the finite causal action interface here;
other context recognizers require an explicit further paid offer.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import gcd
from functools import reduce
from types import MappingProxyType
from causal_native_package import u,blob,Reader as Code,finish,index
from pst_memory_bridge import Gate
from signed_quadratic_observer import Op,canonical,rational_vector,dot
from role_old_law import old_definition,OldReader,Resources,exact_map
from predictive_state_operations import Refused

def zz(x):return u(2*x if x>=0 else -2*x-1)
def unzz(R):
    n=R.uint();return n//2 if n%2==0 else -(n//2)-1
def charge(W,n=1,r=0,k='sqa'):
    if W is not None:W.charge(n,r,k)
def vector_wire(v):
    v=tuple(v)
    if any(type(x)is not int for x in v):raise ValueError('actual signed coefficient')
    a=b'\0'+b''.join(map(zz,v));D=tuple((i,x)for i,x in enumerate(v)if x)
    b=b'\1'+u(len(D))+b''.join(u(i)+zz(x)for i,x in D)
    return min((a,b),key=lambda z:(len(z),z))
def vector_read(R,n):
    k=R.raw(1)[0]
    if k==0:return tuple(unzz(R)for _ in range(n))
    if k!=1:raise ValueError('actual signed vector storage')
    A=[0]*n;p=-1
    for _ in range(R.uint()):
        j=R.uint();v=unzz(R)
        if not p<j<n or not v:raise ValueError('canonical actual sparse row')
        A[j]=v;p=j
    return tuple(A)
def sparse(v):return tuple((i,x)for i,x in enumerate(v)if x)
def dense(a,n):
    D=dict(a);return tuple(D.get(i,0)for i in range(n))
def round_signed(n,d):
    if d<=0:raise ValueError('actual positive denominator')
    z=(2*abs(n)+d)//(2*d)
    return z if n>=0 else -z
def grid(v,B,W=None):
    a=tuple(v);m=max(map(abs,a),default=0)
    if not m:return a
    charge(W,len(a),len(a),'actual_projective_grid_round')
    y=tuple(round_signed(B*x,m)for x in a)
    return tuple(-x for x in y)if next(x for x in y if x)<0 else y
def matrix_wire(A):
    return b''.join(vector_wire(dense(r,A.n))for r in A.rows)
def primitive(A):
    # One common scalar gcd/sign, never independent rows.
    R=tuple(x for row in A.rows for j,x in row)
    g=reduce(gcd,(abs(x)for x in R),0)
    if not g:return A
    if R[0]<0:g=-g
    return Op(A.n,tuple(tuple((j,x//g)for j,x in r)for r in A.rows))
def identity(n):return Op(n,tuple(((i,1),)for i in range(n)))

@dataclass(frozen=True)
class Structure:
    n:int
    B:int
    initial:tuple
    actions:tuple # sorted (actual raw byte, Op), default identity
    def __post_init__(self):
        if type(self.n)is not int or self.n<1 or type(self.B)is not int or self.B<1:raise ValueError('actual finite state grid')
        x=tuple(self.initial);A=tuple(self.actions)
        if len(x)!=self.n or any(type(v)is not int for v in x)or grid(x,self.B)!=x:raise ValueError('canonical actual grid state')
        if any(type(c)is not int or not 0<=c<256 or not isinstance(T,Op)or T.n!=self.n or primitive(T)!=T or T==identity(self.n)for c,T in A)or tuple(c for c,T in A)!=tuple(sorted(set(c for c,T in A))):raise ValueError('canonical actual nonidentity action bank')
        object.__setattr__(self,'initial',x);object.__setattr__(self,'actions',A);object.__setattr__(self,'D',MappingProxyType(dict(A)))
    @classmethod
    def build(cls,B,x,actions):
        x=tuple(x);n=len(x);A=tuple(sorted((c,primitive(T))for c,T in actions));I=identity(n)
        return cls(n,B,grid(x,B),tuple((c,T)for c,T in A if T!=I))
    @property
    def state_bits(self):return self.n*(2*self.B).bit_length() # actual fixed signed grid lane
    def step(self,x,c,W=None):
        T=self.D.get(c)
        return x if T is None else grid(tuple(dot(r,x,W)for r in T.rows),self.B,W)
    def wire(self):
        A={matrix_wire(T):T for _,T in self.actions};V=tuple(sorted(A));D={z:i for i,z in enumerate(V)}
        return u(self.n)+u(self.B)+vector_wire(self.initial)+u(len(V))+b''.join(V)+u(len(self.actions))+b''.join(bytes((c,))+u(D[matrix_wire(T)])for c,T in self.actions)
    @classmethod
    def read(cls,w):
        R=Code(w);n=R.uint();B=R.uint();x=vector_read(R,n);A=[]
        for _ in range(R.uint()):A.append(Op(n,tuple(sparse(vector_read(R,n))for j in range(n))))
        D=[]
        for _ in range(R.uint()):
            c=R.raw(1)[0];j=R.uint();index(j,len(A));D.append((c,A[j]))
        X=cls(n,B,x,tuple(D));finish(R,X.wire());return X

@dataclass(frozen=True)
class Tickets:
    A:tuple
    def __post_init__(self):
        A=tuple(self.A)
        if not A or any(type(c)is not int or not 0<=c<256 or type(v)is not int or v<1 for c,v in A)or tuple(c for c,v in A)!=tuple(sorted(set(c for c,v in A)))or reduce(gcd,(v for c,v in A))!=1:raise ValueError('canonical proper integer row')
        object.__setattr__(self,'A',A);object.__setattr__(self,'Z',sum(v for c,v in A));object.__setattr__(self,'D',MappingProxyType(dict(A)))
    @classmethod
    def build(cls,A):
        D={c:v for c,v in A if v};g=reduce(gcd,D.values(),0)
        if not g:raise ValueError('actual nonempty decoder')
        return cls(tuple(sorted((c,v//g)for c,v in D.items())))
    def prob(self,c):return F(self.D.get(c,0),self.Z)
    def wire(self):return u(len(self.A))+b''.join(bytes((c,))+u(v)for c,v in self.A)
    @classmethod
    def read_from(cls,R):return cls(tuple((R.raw(1)[0],R.uint())for _ in range(R.uint())))

@dataclass(frozen=True)
class FactorHead:
    """Actual shared signed energy factors with proper decoded byte
    rows per factor. Arbitrary output distributions, not point words."""
    n:int
    lanes:tuple # (signed dense vector, Tickets)
    def __post_init__(self):
        A=tuple((tuple(v),r)for v,r in self.lanes)
        if not A or any(len(v)!=self.n or any(type(x)is not int for x in v)or not any(v)or next(x for x in v if x)<0 or not isinstance(r,Tickets)for v,r in A):raise ValueError('actual signed factor decoder')
        if A!=tuple(sorted(A,key=lambda z:vector_wire(z[0])+z[1].wire())):raise ValueError('canonical signed factor order')
        if reduce(gcd,(abs(x)for v,r in A for x in v),0)!=1:raise ValueError('canonical common energy scale')
        object.__setattr__(self,'lanes',A)
    @classmethod
    def build(cls,F0,rows):
        A=[]
        for v,r in zip(F0,rows,strict=True):
            v=tuple(v)
            if not any(v):continue
            if next(x for x in v if x)<0:v=tuple(-x for x in v)
            A.append((v,r))
        if not A:raise ValueError('actual nonempty factor head')
        g=reduce(gcd,(abs(x)for v,r in A for x in v))
        A=tuple(sorted(((tuple(x//g for x in v),r)for v,r in A),key=lambda z:vector_wire(z[0])+z[1].wire()))
        return cls(len(A[0][0]),A)
    def distribution(self,x,W=None):
        D={};Z=0
        for v,r in self.lanes:
            charge(W,len(v),len(D),'actual_signed_factor_energy')
            a=sum(i*j for i,j in zip(v,x))**2
            if not a:continue
            Z+=a
            for c,w in r.A:D[c]=D.get(c,F(0))+F(a*w,r.Z)
        return None if not Z else {c:v/Z for c,v in D.items()}
    def wire(self):return b'\0'+u(len(self.lanes))+b''.join(vector_wire(v)+r.wire()for v,r in self.lanes)
    @classmethod
    def read_from(cls,R,n):return cls(n,tuple((vector_read(R,n),Tickets.read_from(R))for _ in range(R.uint())))

@dataclass(frozen=True)
class TableHead:
    """Strong same-state unrestricted categorical empirical control.
    Actual unseen grid-state row absent => old law."""
    n:int
    rows:tuple
    def __post_init__(self):
        A=tuple((tuple(x),r)for x,r in self.rows)
        if not A or any(len(x)!=self.n or any(type(v)is not int for v in x)or not isinstance(r,Tickets)for x,r in A)or tuple(x for x,r in A)!=tuple(sorted(set(x for x,r in A))):raise ValueError('actual canonical state row table')
        object.__setattr__(self,'rows',A);object.__setattr__(self,'D',MappingProxyType(dict(A)))
    def distribution(self,x,W=None):
        r=self.D.get(x);return None if r is None else {c:F(v,r.Z)for c,v in r.A}
    def wire(self):return b'\1'+u(len(self.rows))+b''.join(vector_wire(x)+r.wire()for x,r in self.rows)
    @classmethod
    def read_from(cls,R,n):return cls(n,tuple((vector_read(R,n),Tickets.read_from(R))for _ in range(R.uint())))

def head_read(w,n):
    R=Code(w);k=R.raw(1)[0]
    if k not in(0,1):raise ValueError('actual SQA head tag')
    H=(FactorHead if k==0 else TableHead).read_from(R,n);finish(R,H.wire());return H

def base_control(cp):
    if cp.startswith(b'ICP1'):
        from dgr_innovation_source_driver import Control
        from dgr_innovation_readout import powers
        C=Control.read(cp)
        if C.order!=0:raise ValueError('actual frozen static corrected DGR required')
        w=powers(C.rate,dict(zip(C.O,dict(C.rows).get(0,(0,)*len(C.O)))),None)
        return C.base,w
    old_definition(cp);return cp,{}

@dataclass(frozen=True)
class Model:
    old:bytes
    S:Structure
    H:object
    gate:Gate
    def __post_init__(self):
        if type(self.old)is not bytes or not isinstance(self.S,Structure)or not isinstance(self.H,(FactorHead,TableHead))or self.H.n!=self.S.n or not isinstance(self.gate,Gate):raise ValueError('actual complete signed raw model')
        base_control(self.old)
        if isinstance(self.H,TableHead)and any(grid(x,self.S.B)!=x for x,r in self.H.rows):raise ValueError('actual table state grid')
    def prefix_size(self):
        a,b=len(self.S.wire()),len(self.H.wire());return 4+len(u(len(self.old)))+len(self.old)+len(u(a))+a+len(u(b))+b
    def prefix(self):return b'SQA1'+blob(self.old)+blob(self.S.wire())+blob(self.H.wire())
    def wire(self):return self.prefix()+self.gate.wire()
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b'SQA1':raise ValueError('actual signed raw checkpoint')
        old=R.blob();S=Structure.read(R.blob());H=head_read(R.blob(),S.n)
        X=cls(old,S,H,Gate(R.uint(),R.uint()));finish(R,X.wire());return X
    def reader(self,resources):return Online(self,resources)

class CorrectedOld:
    """Exact/interval ordinary old observer with actual static ICP1
    odds. Same public raw prefix, no DGR branch clone. Denominator
    directed box extrema use existing verified implementation."""
    def __init__(self,cp,R):
        c,w=base_control(cp);self.w=w;self.old=OldReader(old_definition(c),R,track_public=False);self.exact=self.old.exact;self.failed=False
    def reset(self):self.old.reset();self.failed=False
    def denom(self,P):
        if not self.w:return F(1),F(1)
        from dgr_innovation_discovery import box_extremum
        W=[];L=[];H=[]
        for c,a in self.w.items():
            x,y=P[c];W.append(a);L.append(x);H.append(y)
        if len(W)<256:
            W.append(F(1));L.append(max(F(0),1-sum(H)));H.append(min(F(1),1-sum(L[:-1])))
        z=box_extremum(W,L,H)
        if not 0<z[0]<=z[1]:raise Refused('actual corrected denominator unresolved')
        return z
    def _q(self,c,p,z):
        a,b=p;l,h=z;g=self.w.get(c,F(1))
        return a*g/h,min(F(1),b*g/l)
    def weights(self):
        if self.failed:raise RuntimeError('actual observer invalid after refusal; reset/replay')
        P=self.old.weights();z=self.denom(P);return tuple(self._q(c,p,z)for c,p in enumerate(P))
    def observe(self,c):
        if self.failed:raise RuntimeError('actual observer invalid after refusal; reset/replay')
        index(c,256)
        try:
            z=self.denom({y:self.old.p(y)for y in self.w});return self._q(c,self.old.observe(c),z)
        except BaseException:self.failed=True;raise
    def close(self):self.old.close()

class Online:
    def __init__(self,M,R):
        self.M=M;self.old=CorrectedOld(M.old,R);self.exact=self.old.exact;self.reset()
    def reset(self):self.old.reset();self.x=self.M.S.initial;self.row=self.M.H.distribution(self.x);self.failed=False
    def _law(self,c,p):
        if self.row is None:return p,(F(1),F(1))
        a=self.M.gate.rate;r=self.row.get(c,F(0));l,h=p
        return ((1-a)*l+a*r,(1-a)*h+a*r),(1-a+a*r/h,1-a+a*r/l)
    def law(self):
        if self.failed:raise RuntimeError('actual observer invalid after refusal; reset/replay')
        A=tuple(self._law(c,p)[0]for c,p in enumerate(self.old.weights()))
        return tuple(x[0]for x in A)if self.exact else A
    def greedy(self):
        A=self.law();return min(range(256),key=lambda c:(-A[c],c))if self.exact else exact_map(A)
    def observe_ratio(self,c):
        if self.failed:raise RuntimeError('actual observer invalid after refusal; reset/replay')
        index(c,256)
        try:
            z=self._law(c,self.old.observe(c));x=self.M.S.step(self.x,c)
            if x!=self.x:self.x=x;self.row=self.M.H.distribution(x)
            return z
        except BaseException:self.failed=True;raise
    def observe(self,c):
        a,_=self.observe_ratio(c);return a[0]if self.exact else a
    def close(self):self.old.close()
