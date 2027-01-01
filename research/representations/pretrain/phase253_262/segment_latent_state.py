"""Portable NEW proper posterior state from directed source evidence.

The exact original state may have unknown positive coefficients because
old target probabilities were directed intervals. Choosing upper
endpoints preserves the entire factor DAG, yields an exact portable
normalized density and a certified ONE-CUT future-law domination.
This does NOT reconstruct the original exact posterior. Full future
debit/state/code cost must be included; refuse if needed precision or
normalizer resource not available.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from bayesian_marked_forest import Bank,Component,C,V,A,M,Refused,guard,integral
from latent_identity_registry import snapshot_wire

def _floor_log2(x):
    if x<=0:raise ValueError("positive coefficient")
    a,b=x.numerator,x.denominator;e=a.bit_length()-b.bit_length()
    smaller=(a<(b<<e))if e>=0 else((a<<(-e))<b)
    if smaller:e-=1
    return e

def upward(x,bits,L):
    """Smallest dyadic at actual relative mantissa width, rounding UP.
    For fixed positive x, grids nested as bits increases, so upper
    coefficient nonincreasing. No invented precision; caller offers
    actual full state/quality resource."""
    if not x:return F(0)
    if type(bits)is not int or bits<1:raise ValueError("actual positive mantissa width")
    e=_floor_log2(x);s=e-bits+1;a,b=x.numerator,x.denominator
    if L.bits is not None and max(a.bit_length()+max(0,-s),b.bit_length()+max(0,s),abs(s)+1)>L.bits:
        raise Refused("actual upward coefficient temporary width")
    if s>=0:
        den=b<<s;z=F(((a+den-1)//den)<<s)
    else:
        num=a<<(-s);z=F((num+b-1)//b,1<<(-s))
    guard(L,z)
    if z<x:raise AssertionError("upward coefficient")
    return z

@dataclass(frozen=True)
class StateEnvelope:
    original:object
    epoch:int
    revision:int
    bank:object
    bank_epoch:int
    beta:F
    constants:int
    bits:object
    def wire(self):
        if self.original.epoch!=self.epoch or self.original.D.revision!=self.revision or self.bank.epoch!=self.bank_epoch:
            raise ValueError("actual same committed posterior envelope")
        return snapshot_wire(self.bank)

def upper_state(B,bits=None):
    """Exact rational upper coefficient DAG U for actual likelihood P.
    For each disjoint prior component, U>=P>=0, E(U) exact.
    New normalized density ν dominates μ by at least Z_lo(P)/E(U);
    multiply across actual independent prior components. Integrating
    ANY same future proper causal protocol preserves this bound.
    Directed source likelihood and online state remain separate.
    """
    D=B.D;L=D.L;B._check(B.components)
    if bits is not None and(type(bits)is not int or bits<1):raise ValueError("actual offered physical coefficient precision")
    S=set();todo=[c.root for c in B.components];held=0;I={};E={};constants=0
    try:
        while todo:
            i=todo.pop();L.charge()
            if i in S:continue
            L.take(3);held+=3;S.add(i);w=D.nodes[i]
            if w[0]in(A,M):todo.extend(w[1:])
        for i in sorted(S):
            w=D.nodes[i];L.charge();tag=w[0]
            if tag==C:
                x=w[1][1];z=x if bits is None else upward(x,bits,L)
                I[i]=D.constant((z,z));E[i]=w[1][0]==z;constants+=1
            elif tag==V:I[i]=D.var(w[1],w[2]);E[i]=True
            else:
                I[i]=(D.add if tag==A else D.mul)(I[w[1]],I[w[2]])
                E[i]=E[w[1]]and E[w[2]]
        C0=[];beta=F(1)
        for c in B.components:
            r=I[c.root];z=integral(D,r)
            if not 0<z[0]==z[1]:raise Refused("actual exact upper posterior normalizer")
            if not E[c.root]:
                beta*=min(F(1),c.mass[0]/z[0]);guard(L,beta)
            if D.scopes[r]:C0.append(Component(r,D.scopes[r],z))
        C0.sort(key=lambda x:min(x.rows));N=Bank(D);N.components=tuple(C0);N._check(N.components)
        return StateEnvelope(B,B.epoch,D.revision,N,N.epoch,beta,constants,bits)
    finally:L.release(held)

