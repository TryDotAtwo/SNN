"""Actual shared SRP1 structural role-count donor reweighting.
Neutral λ=0 reproduces exactly original JQG2 law. Role output is
computed from normalized complete code-path posterior of observed prior
donor value, never raw occurrence ID or current target parse.
"""
from fractions import Fraction as F
from dataclasses import dataclass
from math import comb
from causal_native_package import Reader,u,blob,finish
from phase234_query_library import decode as decode_old
from subspan_role_program import Model as Role

@dataclass(frozen=True)
class Model:
    old:bytes
    role:Role
    rate:F
    def __post_init__(self):
        _,_,G,D,w=decode_old(self.old)
        if G.query_delims or not isinstance(self.role,Role)or self.role.context!=1 or self.role.types<2 or not 0<self.rate<1 or not D:raise ValueError('actual positive shared output role program and strict old donor support')
        if any(r not in set(r.independent())or len(set(r.render.variables))!=len(r.render.variables)or r.arity!=len(r.render.variables)for r in D):raise ValueError('actual full independent output domain; general recipe fallback separate')
        if {t for q in G.templates for t in q.namespaces}!={0}:raise ValueError('actual single typed raw bridge')
    def wire(self):return b'QRL1'+blob(self.old)+blob(self.role.wire())+u(self.rate.numerator)+u(self.rate.denominator)
    @classmethod
    def read(cls,w):
        R=Reader(w)
        if R.raw(4)!=b'QRL1':raise ValueError('actual QRL1')
        M=cls(R.blob(),Role.read(R.blob()),F(R.uint(),R.uint()));finish(R,M.wire());return M

def linear_product(terms):
    """Coefficients of product ∏(a(1−λ)+bλ), in standard Bernstein
    degree d. General arbitrary arity, exact positive rational."""
    z=[F(1)]
    for a,b in terms:
        q=[F(0)]*(len(z)+1)
        for i,v in enumerate(z):q[i]+=v*a;q[i+1]+=v*b
        z=q
    d=len(z)-1;return tuple(v/comb(d,i)for i,v in enumerate(z))

def table(Q,features):
    if not Q:return None
    raw=tuple(v for v,h in Q);k=len(raw[0]);V=tuple(tuple(sorted({w[s]for w in raw}))for s in range(k));assert len(raw)==len(set(raw));from math import prod
    if len(raw)!=prod(map(len,V)):raise ValueError('actual complete independent donor domain')
    F0=tuple({v:features(s,v)for v in T}for s,T in enumerate(V));active=tuple(s for s,D in enumerate(F0)if len(set(D.values()))>1);n0=len(raw);h0=sum(h for v,h in Q)
    # Cancel actual constant-slot linear weight factors from numerator
    # and denominator, exact for all strict rates. No shape assumption.
    if not active:return ((F(h0,n0),),(F(1),),F(h0,n0),0)
    N=linear_product((len(V[s]),sum(F0[s].values(),F(0)))for s in active);H=[F(0)]*len(N)
    for v,hit in Q:
        if hit:
            a=linear_product((F(1),F0[s][v[s]])for s in active);H=[x+y for x,y in zip(H,a,strict=True)]
    # Cancel multiplicities of constant donor slots via actual full
    # domain cardinality, numerator still counted original hit tuples.
    m=prod(len(V[s])for s in range(k)if s not in active);H=tuple(x/m for x in H);assert H[0]/N[0]==F(h0,n0);return H,N,F(h0,n0),len(active)

def bernstein(P,z):
    n=len(P)-1;return sum(comb(n,i)*p*z**i*(1-z)**(n-i)for i,p in enumerate(P))
def ratio(row,tickets,z):
    B,Q=row;W=sum(tickets);d=F(0)
    for j,r in enumerate(Q):
        if r is None:continue
        h,n,p,_=r;x=bernstein(h,z);y=bernstein(n,z)
        if not y:raise ValueError('actual rate boundary undefined')
        d+=F(tickets[j+1],W)*(x/y-p)
    lo=1+d/(B[1]if d>0 else B[0]);hi=1+d/(B[0]if d>0 else B[1]);return lo,hi
