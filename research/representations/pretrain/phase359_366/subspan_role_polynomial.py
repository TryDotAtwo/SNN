"""Actual Chart x deterministic role-state polynomial path inference.

A selected physical operation ticket multiplier t occurs once at every
actual use along each descriptor path. Complete positive path weights
are polynomials with nonnegative integer coefficients, shared across
all uses. Fixed rational tickets admit one per-byte integer gauge
D^n (LCM of actual denominators) in addition to base descriptor gauge.
No target-conditioned path filtering, no raw loader.

Forward/back exact product chart. All expected role/atom occurrence
counts and forced same-path occurrence-role conjunctions retain full
path correlation. Coefficient ratio and positive interval polynomial
transform provide robust exact bounds. Direct all-literal-edge route
is general; original one-state unit neutral policy delegates existing
base Chart. Resource refusal does NOT alter path law or exclude code.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import gcd
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from soft_atom_code import Chart,Int
from subspan_role_program import Model

ZERO=();ONE=(1,)

class Poly:
    def __init__(self,I):self.I=I
    @staticmethod
    def trim(x):
        j=len(x)
        while j and not x[j-1]:j-=1
        return tuple(x[:j])
    def add(self,a,b):
        if not a:return b
        if not b:return a
        I=self.I;H=Arena(I.L)
        try:
            n=max(len(a),len(b));H.add(2*n);return self.trim([I.add(a[j]if j<len(a)else 0,b[j]if j<len(b)else 0)for j in range(n)])
        finally:H.close()
    def mul(self,a,b):
        if not a or not b:return ZERO
        if a==ONE:return b
        if b==ONE:return a
        I=self.I;H=Arena(I.L)
        try:
            n=len(a)+len(b)-1;H.add(2*n);z=[0]*n
            for i,x in enumerate(a):
                if not x:continue
                for j,y in enumerate(b):
                    if y:z[i+j]=I.add(z[i+j],I.mul(x,y))
            return self.trim(z)
        finally:H.close()
    def scale(self,a,weight,shift,mark):
        if not a:return ZERO
        H=Arena(self.I.L)
        try:H.add(2*(len(a)+int(mark)));return (0,)*mark+tuple(self.I.sh(self.I.mul(x,weight),shift)for x in a)
        finally:H.close()
    def hom(self,P,n,d,D):
        """d^D P(n/d), exact positive integer Horner."""
        if not P:return 0
        I=self.I;p=P[-1];z=1
        for x in reversed(P[:-1]):
            z=I.mul(z,d);p=I.add(I.mul(p,n),I.mul(x,z))
        for _ in range(D-len(P)+1):p=I.mul(p,d)
        return p
    def transform(self,P,a,b,D):
        """(den*(1+x))^D P((A+B*x)/(den*(1+x))).
        Same positive homogeneous transform for numerator/denominator.
        O(D^2) integer operations by Horner, no signed cancellation.
        """
        a,b=map(F,(a,b));I=self.I;d=I.mul(a.denominator//gcd(a.denominator,b.denominator),b.denominator);A=I.mul(a.numerator,d//a.denominator);B=I.mul(b.numerator,d//b.denominator)
        V=(A,B);U=(d,d);z=(P[D],)if D<len(P)and P[D]else ZERO;q=ONE
        for j in range(D-1,-1,-1):
            q=self.mul(q,U);x=P[j]if j<len(P)else 0
            z=self.add(self.mul(z,V),tuple(I.mul(x,y)for y in q)if x else ZERO)
        return z


def _ticket(t):
    if type(t)is not int and not isinstance(t,F)or t<=0:raise ValueError('actual positive rational ticket multiplier')
    return F(t)


def ratio(P,Q,I,t=F(1)):
    t=_ticket(t);A=Poly(I);D=max(len(P),len(Q))-1
    return I.ratio(A.hom(P,t.numerator,t.denominator,D),A.hom(Q,t.numerator,t.denominator,D))


def ratio_bounds(P,Q,I,interval=None):
    """Complete t>0 power-basis ratio hull, or exact positive
    fractional-linear interval transform. Same underlying path support
    ensures every positive numerator coefficient has denominator.
    """
    if interval is not None:
        a,b=map(F,interval)
        if not 0<=a<=b:raise ValueError('actual nonnegative ticket interval')
        if a==b and a>0:v=ratio(P,Q,I,a);return v,v
        if a==b:raise ValueError('actual nonzero-width positive ticket domain')
        A=Poly(I);D=max(len(P),len(Q))-1;P=A.transform(P,a,b,D);Q=A.transform(Q,a,b,D)
    V=[]
    for j in range(max(len(P),len(Q))):
        a=P[j]if j<len(P)else 0;b=Q[j]if j<len(Q)else 0
        if a and not b:raise ArithmeticError('actual numerator support not subset of path partition')
        if b:V.append(I.ratio(a,b))
    if not V:raise ArithmeticError('actual positive code partition polynomial')
    return min(V),max(V)


def covariance(P,Q,I):
    """d(M/Z)/d log(t) at t=1, same-path mark/count covariance."""
    a=b=c=d=0
    for j,v in enumerate(P):a=I.add(a,v);b=I.add(b,I.mul(j,v))
    for j,v in enumerate(Q):c=I.add(c,v);d=I.add(d,I.mul(j,v))
    x,y=I.mul(b,c),I.mul(a,d);z=I.mul(c,c);I.admit(max(x.bit_length(),y.bit_length())+1)
    if not z:raise ArithmeticError('actual positive path partition')
    return F(x-y,z)

@dataclass(frozen=True)
class Use:
    slot:tuple
    features:tuple
    atom:object
    occurrence:object
    roles:tuple
    mass:tuple # complete all-path usage weight polynomial for this product edge


class Profile:
    def __init__(self,C,M,context=(),mark=None,*,force_product=False):
        if not isinstance(C,Chart)or not isinstance(M,Model)or type(force_product)is not bool:raise ValueError('actual complete causal descriptor chart and shared role program')
        C.check();context=tuple(context)
        if len(context)!=M.context or any(type(x)is not int or x<0 for x in context):raise ValueError('actual declared causal role features')
        if mark is not None:M.action(mark)
        self.C=C;self.M=M;self.context=context;self.mark=mark;self.I=Int(C.L);self.P=Poly(self.I);self.H=Arena(C.L);self.F=self.R=None;self.M0={};self.valid=False;self.fast=False
        try:
            self.fast=not force_product and mark is None and M==Model.neutral(M.context)
            if self.fast:
                self.Z=(C.Z,)
                for e in C.edges:self._put(self.M0,(0,e.atom),(C.numerator(e),),self.H)
                self.valid=True;return
            d=1
            for row in M.rows:
                for a in (row.default,*(r.action for r in row.rules)):
                    q=a.ticket.denominator;d=self.I.mul(d//gcd(d,q),q)
            self.H.add(C.n+1);self.power=[1]*(C.n+1)
            for j in range(1,C.n+1):self.power[j]=self.I.mul(self.power[j-1],d)
            self.H.add(2*(C.n+1));F0=[{}for _ in range(C.n+1)];self.F=F0;self._put(F0[0],0,ONE,self.H)
            for i in range(C.n):
                for q,a in F0[i].items():
                    for b,s,f,k,v,act,slot,atom,occ in self._edges(i,q):self._put(F0[b],s,self.P.scale(a,f,k,slot==mark),self.H)
            Z=ZERO
            for a in F0[-1].values():Z=self.P.add(Z,a)
            if not Z:raise ArithmeticError('actual positive full code path partition')
            self.H.add(len(Z));self.Z=Z;R=[{}for _ in range(C.n+1)];self.R=R
            for q in F0[-1]:self._put(R[-1],q,ONE,self.H)
            for i in reversed(range(C.n)):
                for q in F0[i]:
                    z=ZERO
                    for b,s,f,k,v,act,slot,atom,occ in self._edges(i,q):z=self.P.add(z,self.P.scale(R[b][s],f,k,slot==mark))
                    self._put(R[i],q,z,self.H)
            if R[0][0]!=Z:raise ArithmeticError('actual exact marked product chart partition parity')
            for e in self._uses():
                if e.atom is not None:
                    for r in e.roles:self._put(self.M0,(r,e.atom),e.mass,self.H)
            self.valid=True
        except BaseException:self.close();raise
    def close(self):self.valid=False;self.F=self.R=None;self.power=();self.Z=ZERO;self.M0.clear();self.H.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def check(self):
        if not self.valid:raise ValueError('actual complete live role polynomial profile')
        self.C.check()
    def _put(self,D,key,p,H):
        if not p:return
        old=D.get(key,ZERO);z=self.P.add(old,p)
        H.add(len(z)-len(old)+(0 if old else 1));D[key]=z
    def _edges(self,i,q):
        C=self.C;M=self.M;row=M.rows[q];I=self.I
        def make(j,atom,occ,shift):
            x=M.features(C,i,j,atom,self.context);k,a=row.select(x,C.L);n,d=a.ticket.numerator,a.ticket.denominator;z=self.power[j-i]
            if z%d:raise ArithmeticError('actual per-byte integer ticket gauge')
            return j,a.next,I.mul(n,z//d),shift,x,a,(q,k),atom,occ
        for j in range(i+1,C.n+1):C.L.charge();yield make(j,None,None,C._literal_shift(j-i))
        for e in C.start[i]:C.L.charge();yield make(e.end,e.atom,e.id,e.shift)
    def _uses(self):
        for i,A in enumerate(self.F[:-1]):
            for q,a in A.items():
                for b,s,f,k,v,act,slot,atom,occ in self._edges(i,q):
                    z=self.P.scale(self.P.mul(a,self.R[b][s]),f,k,slot==self.mark);yield Use(slot,v,atom,occ,act.roles if atom is not None else (),z)
    def uses(self,*,atom_only=False):
        self.check()
        if type(atom_only)is not bool:raise ValueError('actual complete role exposure scope')
        if self.fast:
            C=self.C;M=self.M;slot=(0,-1)
            for e in C.edges:
                x=M.features(C,e.start,e.end,e.atom,self.context);yield Use(slot,x,e.atom,e.id,(0,),(C.numerator(e),))
            if not atom_only:
                for i in range(C.n):
                    for j in range(i+1,C.n+1):
                        C.L.charge();x=M.features(C,i,j,None,self.context);w=self.I.sh(self.I.mul(C.F[i],C.backward(j)),C._literal_shift(j-i));yield Use(slot,x,None,None,(),(w,))
        else:
            for e in self._uses():
                if not atom_only or e.atom is not None:yield e
    def counts(self,t=F(1)):
        self.check();t=_ticket(t);D=len(self.Z)-1;I=self.I;A=self.P;z=A.hom(self.Z,t.numerator,t.denominator,D)
        if any(len(p)>len(self.Z)for p in self.M0.values()):raise ArithmeticError('actual moment degree beyond positive path partition')
        return {k:I.ratio(A.hom(p,t.numerator,t.denominator,D),z)for k,p in self.M0.items()}
    def intervals(self,box=None):
        self.check();return {k:ratio_bounds(p,self.Z,self.I,box)for k,p in self.M0.items()}
    def derivatives(self):
        self.check();return {k:covariance(p,self.Z,self.I)for k,p in self.M0.items()}
    def joint_poly(self,required,*,distinct=False):
        self.check();Q=tuple(required)
        if any(type(r)is not int or not 0<=r<self.M.types for r,e in Q):raise ValueError('actual typed role occurrence conjunction')
        E=tuple((r,self.C._edge(e).id)for r,e in Q)
        if distinct and len({e for r,e in E})!=len(E):return ZERO
        E=tuple(sorted(set(E)))
        if not E:return self.Z
        if self.fast:
            # All actual atom occurrences emit role0 in neutral law.
            x=self.C.joint(tuple(e for r,e in E));n=self.I.mul(x.numerator,self.C.Z)
            if n%x.denominator:raise ArithmeticError('actual base joint integer numerator')
            return (n//x.denominator,)if n else ZERO
        D={};L=self.C.L;H=Arena(L)
        try:
            for j,(r,e)in enumerate(E):D.setdefault(e,[]).append((r,1<<j))
            self.I.admit(len(E)+1);H.add(len(E)+self.C.n+1);F0=[{}for _ in range(self.C.n+1)];self._put(F0[0],(0,0),ONE,H)
            goal=(1<<len(E))-1
            for i in range(self.C.n):
                for (q,m),a in F0[i].items():
                    for b,s,f,k,v,act,slot,atom,occ in self._edges(i,q):
                        j=m
                        for r,z in D.get(occ,()):
                            if r in act.roles:j|=z
                        self._put(F0[b],(s,j),self.P.scale(a,f,k,slot==self.mark),H)
            z=ZERO
            for (q,m),p in F0[-1].items():
                if m==goal:z=self.P.add(z,p)
            return z
        finally:H.close()
    def joint(self,required,t=F(1),*,distinct=False):return ratio(self.joint_poly(required,distinct=distinct),self.Z,self.I,t)
    def receipt(self):
        self.check();return dict(source_token=self.C.bank.source_token,states=len(self.M.rows),roles=self.M.types,raw_bytes=self.C.n,degree=len(self.Z)-1,role_atoms=len(self.M0),neutral_base_route=self.fast,physical_mark=self.mark,peak_bits=self.I.peak_bits,named=self.C.L.receipt())
