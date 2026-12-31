"""Exact integer matvec backend for HCI1 causal base-dependent
operators and fixed packed grid. No Fraction matrix recurrence.
"""
from fractions import Fraction as F
from math import gcd,lcm
from time import perf_counter
import pretrain_native_signed_cone_20261231 as C
import pretrain_native_signed_cone_deploy_20261231 as D

def integers(A,B):
    d=lcm(*(v.denominator for X in (A,B) for r in X for v in r))
    return tuple(tuple(int(v*d) for v in r) for r in A),tuple(tuple(int(v*d) for v in r) for r in B),d
def norm(x):
    g=gcd(*x);return tuple(v//g for v in x) if g else x
def near(n,d):
    a,r=divmod(n,d);return a+int(2*r>=d)

class Engine:
    """Compile static coefficients for each actual class/gate row.
    Base probability n/d supplied causally changes only integer
    combination d*xA+n*xB. Shared denominator cancels state gauge."""
    def __init__(self,H):
        self.H=H;self.C=H.C;self.G=H.geometry;self.cache={};self.compiles=0;self.prepare_seconds=0
        self.steps=0;self.matvecs=0;self.matrix_mul=0;self.matrix_add=0;self.combine_ops=0;self.gcds=0;self.quantizations=0;self.inward=0;self.peak_completed_bits=0
        if self.G is not None:
            q=self.G.q;A=C.mscale(self.C.G,q*q/self.C.H);d=lcm(*(v.denominator for r in A for v in r))
            self.Q=tuple(tuple(int(v*d) for v in r) for r in A);self.Qmax=d
            self.shrink=1-H.delta/2
    def compiled(self,a,g):
        k=a,g
        if k in self.cache:return self.cache[k]
        t=perf_counter();A,B,d=integers(C.mscale(self.H.k[a],g),C.mscale(self.H.r[a],1-g))
        z=A,B,d;self.cache[k]=z;self.compiles+=1;self.prepare_seconds+=perf_counter()-t;return z
    def x(self,s):
        if self.G is None:return s
        # Internally valid grid code: no repeated rational check.
        z=int.from_bytes(s,'little');v=[]
        for m,r,b in zip(self.G.M,self.G.radix,self.G.width):
            z,r0=divmod(z,r if self.G.mode=='mixed_radix' else 1<<b);v.append(r0-m)
        if z:raise ArithmeticError('packed state')
        q=self.G.q;return (q.denominator,)+tuple(x*q.numerator for x in v)
    def inside(self,v):
        return sum(x*q*y for x,r in zip(v,self.Q) for q,y in zip(r,v))<=self.Qmax
    def make(self,y):
        if y[0]<=0:raise ValueError('zero-mass update')
        if self.G is None:self.gcds+=1;return norm(y)
        q=self.G.q;d=y[0]*q.numerator;n=q.denominator
        v=tuple(near(x*n,d) for x in y[1:]);self.quantizations+=1
        if not self.inside(v):
            c=self.shrink;v=tuple(near(x*n*c.numerator,d*c.denominator) for x in y[1:]);self.inward+=1
        if not self.inside(v):raise ArithmeticError('proved inward grid')
        return self.G.encode(v)
    def apply(self,x,A):
        self.matvecs+=1;self.matrix_mul+=len(x)**2;self.matrix_add+=len(x)**2
        return tuple(sum(u*v for u,v in zip(x,r)) for r in zip(*A))
    def step(self,s,a,p,g):
        p,g=C.f(p),C.f(g);x=self.x(s);A,B,d=self.compiled(a,g)
        if not 0<p<=1 or not 0<=g<=1:raise ValueError('positive base class mass')
        # g=0 or g=1 eliminate zero branch before matrix work.
        if not g:
            y=self.apply(x,B);w=F(y[0])*p/(d*x[0])
            # p scale cancels the state, avoid multiplying it.
        elif g==1:
            y=self.apply(x,A);w=F(y[0],d*x[0])
        else:
            u=self.apply(x,A);v=self.apply(x,B);n,z=p.numerator,p.denominator
            y=tuple(z*x+n*v for x,v in zip(u,v));self.combine_ops+=3*len(y)
            w=F(y[0],d*z*x[0])
        if not 0<=w<=1:raise ArithmeticError('positive class mass')
        if not w:return w,None
        self.peak_completed_bits=max(self.peak_completed_bits,sum(abs(x).bit_length()+int(x<0) for x in y));self.steps+=1
        return w,self.make(y)
    def report(self):
        return dict(steps=self.steps,compiled_class_gate_rows=self.compiles,prepare_seconds=self.prepare_seconds,matvecs=self.matvecs,
            integer_mul=self.matrix_mul,integer_add=self.matrix_add,combination_ops=self.combine_ops,gcds=self.gcds,quantizations=self.quantizations,
            inward_fallbacks=self.inward,peak_completed_integer_payload_bits=self.peak_completed_bits,
            cached_matrix_numeric_bits=sum(abs(x).bit_length()+int(x<0) for A,B,d in self.cache.values() for M in (A,B) for r in M for x in r),
            cached_divisor_bits=sum(d.bit_length() for A,B,d in self.cache.values()))
