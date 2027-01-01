"""Exact directed evidence for arbitrary causal persistent expert groups.

Expert e must give a proper next-event law from the SAME observed prefix;
its state evolution is independent of selected group/expert. Group key
is determined BEFORE each observed event. One fixed latent expert per
group, independent groups, common physical rational prior. Exact source
ratio = product_g sum_e prior_e product_{i:g_i=g} q_ie/B_i.
This is not a global shared latent expert, nor a fresh draw each use.

All-use grouping edits change only additive directed log vectors.
Dynamic expert-state/probability changes require actual new source tape
or general positive trajectory contraction; never stale regrouping.
"""
from dataclasses import dataclass
from collections import Counter
from fractions import Fraction as F
from math import gcd,isqrt,ceil
from functools import reduce
from array import array
from types import MappingProxyType
from predictive_state_operations import ticks,ln2_ticks,Refused as WorkRefused
from joint_latent_parse import Refused
from latent_rule_provenance import Arena

REFUSALS=(Refused,WorkRefused,MemoryError,RecursionError)
NEG=-(1<<63)


def prior(tickets):
    T=tuple(tickets)
    if not T or any(type(x)is not int or x<0 for x in T)or T[0]<1:raise ValueError('actual positive old expert prior reserve')
    g=reduce(gcd,T);return tuple(x//g for x in T)


def logpair(r,bits):
    a,b=map(F,r)
    if not 0<=a<=b:raise ValueError('actual nonnegative directed expert ratio')
    return (ticks(a,bits)[0]if a else None,ticks(b,bits)[1]if b else None)


def _ceil(a,b):return -(-a//b)
def _shift(x,d,upper):
    if not x or not d:return x
    if d>=x.bit_length():return int(upper)
    return (x>>d)+int(upper and bool(x&((1<<d)-1)))


class Exp2:
    """Exact dyadic exponent boxes via repeated outward integer roots.
    No huge 2^source_log exponent is ever allocated. Mantissa width
    is derived from directed log resolution + actual prior/term
    integer geometry; optional owner resource refusal is explicit.
    """
    def __init__(self,bits,tickets,L):
        self.bits=bits;self.S=1<<bits;self.T=prior(tickets);self.den=sum(self.T);self.L=L
        # Guarantees at least one unit of lower mantissa for largest
        # finite endpoint with minimum positive prior ticket. Extra
        # precision covers O(bits*terms) directed arithmetic ticks.
        b=bits+self.den.bit_length()+(1+bits*len(self.T)).bit_length()
        if L.bits is not None and 2*b+self.den.bit_length()+3>L.bits:raise Refused('actual directed exp2 mantissa/weight limb cap')
        self.Q=1<<b;self.roots=[];lo=hi=2*self.Q
        for _ in range(bits):
            L.charge();lo=isqrt(lo*self.Q);z=hi*self.Q;hi=isqrt(z);hi+=int(hi*hi<z);self.roots.append((lo,hi))
    def value(self,x,upper):
        q,r=divmod(x,self.S);z=self.Q
        for k in range(self.bits):
            if r&(1<<(self.bits-k-1)):
                self.L.charge();v=z*self.roots[k][int(upper)];z=_ceil(v,self.Q)if upper else v//self.Q
        return q,z
    def endpoint(self,logs,upper):
        J=tuple((x[int(upper)],t)for x,t in zip(logs,self.T)if t and x[int(upper)]is not None)
        if not J:raise Refused('positive actual expert evidence unresolved')
        M=max(x//self.S for x,t in J);a=0
        for x,t in J:
            e,m=self.value(x,upper);v=_ceil(m*t,self.den)if upper else m*t//self.den
            a+=_shift(v,M-e,upper)
        if not a:raise Refused('positive directed expert evidence mantissa')
        return ticks(F(a,self.Q),self.bits)[int(upper)]+M*self.S
    def score(self,logs):
        if len(logs)!=len(self.T):raise ValueError('actual shared expert prior extent')
        return self.endpoint(logs,False),self.endpoint(logs,True)
    def scaled(self,logs):
        """Common upper exponent for exact directed prior tangent.
        If denominator lower vanishes due very wide input boxes,
        caller retains pure-expert upper fallback."""
        M=max(x[1]//self.S for x in logs if x[1]is not None);A=[]
        for l,h in logs:
            if l is None:a=0
            else:e,m=self.value(l,False);a=_shift(m,M-e,False)
            if h is None:b=0
            else:e,m=self.value(h,True);b=_shift(m,M-e,True)
            A.append((a,b))
        return tuple(A)


class Row:
    """Additive exact log endpoint totals plus structural zero counts."""
    def __init__(self,E):
        self.n=0;self.A=[[0,0,0,0]for _ in range(E)]
    def copy(self):
        x=Row(len(self.A));x.n=self.n;x.A=[a.copy()for a in self.A];return x
    def add(self,logs,sign=1):
        if sign not in(-1,1)or len(logs)!=len(self.A):raise ValueError('actual additive occurrence log row')
        self.n+=sign
        if self.n<0:raise AssertionError('actual source occurrence subtraction')
        for a,(l,h) in zip(self.A,logs):
            for k,x in enumerate((l,h)):
                if x is None:a[k+2]+=sign
                else:a[k]+=sign*x
            if any(z<0 or z>self.n for z in a[2:])or not self.n and any(a):raise AssertionError('actual exact zero/log occurrence subtraction')
    def logs(self):return tuple((None if a[2]else a[0],None if a[3]else a[1])for a in self.A)
    def upper(self):return max(h for l,h in self.logs()if h is not None)


class Source:
    """Actual immutable complete directed event expert tape. Packed
    signed endpoint array with exact unbounded list fallback. Owner
    certifies proper expert predictions and actual chronological
    source identity; no hidden labels/weights or future context here.
    """
    def __init__(self,E,bits,L,W,source_token,old_token,expected):
        if type(E)is not int or E<1 or type(bits)is not int or bits<1 or source_token is None or old_token is None or type(expected)is not int or expected<1:raise ValueError('actual source/old/expert identity and extent')
        self.E=E;self.bits=bits;self.S=1<<bits;self.L=L;self.W=W;self.source_token=source_token;self.old_token=old_token;self.expected=expected;self.A=Arena(L);self.data=array('q');self.n=0;self.sealed=False
    def close(self):self.data=[];self.A.close();self.sealed=False
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def add(self,ratios,*,owner_certified=False):
        if self.sealed or self.n>=self.expected or owner_certified is not True:raise ValueError('actual proper independently evolved expert source row')
        R=tuple(tuple(map(F,q))for q in ratios)
        if len(R)!=self.E or R[0]!=(F(1),F(1)):raise ValueError('actual exact strongest old expert0')
        self.W.charge(self.E,kind='actual directed prequential expert source logs')
        Q=tuple(logpair(q,self.bits)for q in R);self.A.add(2*self.E)
        try:
            if isinstance(self.data,array)and any(x is not None and not NEG<x<1<<63 for a in Q for x in a):
                self.A.add(len(self.data))
                try:self.data=[None if x==NEG else x for x in self.data]
                finally:self.A.drop(2*self.E*self.n)
            if isinstance(self.data,array):self.data.extend(NEG if x is None else x for a in Q for x in a)
            else:self.data.extend(x for a in Q for x in a)
            self.n+=1
        except BaseException:self.close();raise
    def seal(self):
        if self.n!=self.expected or self.sealed:raise ValueError('actual complete event expert source')
        self.sealed=True;return self
    def row(self,i):
        if not self.sealed or not 0<=i<self.n:raise ValueError('actual complete expert event position')
        p=2*self.E*i;z=self.data[p:p+2*self.E]
        if isinstance(self.data,array):return tuple((None if a==NEG else a,None if b==NEG else b)for a,b in zip(z[::2],z[1::2]))
        return tuple(zip(z[::2],z[1::2]))


@dataclass(frozen=True)
class Trial:
    owner:object
    epoch:int
    changes:tuple
    rows:object
    scores:object
    tickets:tuple
    raw:tuple
    pure_upper:int


class Epoch:
    """Exact all-use source occurrence regrouping under SAME expert
    laws. Actual operation state/trace owner proves changes complete.
    Source model fee includes operation/architecture and prior; no
    likelihood-only commit is a paid acceptance certificate.
    """
    def __init__(self,S,groups,tickets,*,source_token,causal_certified=False):
        if not S.sealed or causal_certified is not True or source_token!=S.source_token:raise ValueError('actual complete causal group trace certificate')
        self.S=S;self.L=S.L;self.W=S.W;self.T=prior(tickets);self.G=list(groups);self.A=Arena(self.L);self.D={};self.V={};self.rev=0
        if len(self.G)!=S.n or len(self.T)!=S.E:raise ValueError('actual complete causal group/expert extent')
        try:
            self.A.add(S.n)
            for i,g in enumerate(self.G):
                self.W.charge(S.E,kind='actual prequential source group evidence')
                if g not in self.D:self.A.add(2+4*S.E);self.D[g]=Row(S.E)
                self.D[g].add(S.row(i))
            E=Exp2(S.bits,self.T,self.L);self.V={g:E.score(r.logs())for g,r in self.D.items()}
            self.raw=tuple(sum(z[k]for z in self.V.values())for k in(0,1));self.pure_upper=sum(r.upper()for r in self.D.values())
        except BaseException:self.close();raise
    def close(self):self.D.clear();self.V.clear();self.G.clear();self.A.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()

    def trial(self,changes=(),tickets=None,*,causal_certified=False):
        if causal_certified is not True:raise ValueError('actual decoded complete grouping delta')
        T=self.T if tickets is None else prior(tickets);C=tuple(changes);H=Arena(self.L);D={};V={}
        if len(T)!=self.S.E or len({i for i,g in C})!=len(C)or any(type(i)is not int or not 0<=i<self.S.n for i,g in C):raise ValueError('actual distinct in-range changed occurrence identities')
        try:
            def row(g):
                if g not in D:H.add(2+4*self.S.E);D[g]=self.D[g].copy()if g in self.D else Row(self.S.E)
                return D[g]
            C=tuple((i,g)for i,g in C if self.G[i]!=g)
            for i,g in C:
                z=self.S.row(i);self.W.charge(2*self.S.E,kind='actual all-use group occurrence edit')
                row(self.G[i]).add(z,-1);row(g).add(z)
            E=Exp2(self.S.bits,T,self.L);u=self.pure_upper
            for g,r in D.items():u+=(r.upper()if r.n else 0)-(self.D[g].upper()if g in self.D else 0)
            if T==self.T:
                raw=list(self.raw)
                for g,r in D.items():
                    z=E.score(r.logs())if r.n else (0,0);V[g]=z;old=self.V.get(g,(0,0))
                    for k in(0,1):raw[k]+=z[k]-old[k]
            else:
                raw=[0,0]
                for g in self.D.keys()|D.keys():
                    r=D.get(g,self.D.get(g));z=E.score(r.logs())if r.n else(0,0);H.add(2);V[g]=z
                    for k in(0,1):raw[k]+=z[k]
            return Trial(self,self.rev,C,MappingProxyType(D),MappingProxyType(V),T,tuple(raw),u)
        finally:H.close()
    def commit(self,A,*,owner_admitted=False):
        if not isinstance(A,Trial)or A.owner is not self or A.epoch!=self.rev or owner_admitted is not True:raise ValueError('actual independent verified paid edit at current source epoch')
        try:
            old=len(self.D);new=sum(r.n>0 for r in A.rows.values())-sum(g in self.D for g in A.rows)
            if new>0:self.A.add(new*(2+4*self.S.E))
            for i,g in A.changes:self.G[i]=g
            for g,r in A.rows.items():
                if r.n:self.D[g]=r
                else:self.D.pop(g,None)
            for g,z in A.scores.items():
                if g in self.D:self.V[g]=z
                else:self.V.pop(g,None)
            if new<0:self.A.drop(-new*(2+4*self.S.E))
            self.T=A.tickets;self.raw=A.raw;self.pure_upper=A.pure_upper;self.rev+=1
        except BaseException:self.close();raise

    def prior_upper(self,tickets=None):
        """Certified concave all-shared-prior tangent. Natural log
        derivative at normalized pi: G_e=sum_g A_ge/(pi·A_g),
        pi·G=#groups. Max over simplex gives tangent gap. If wide
        directed mantissa unresolved, retain pure expert per-group U."""
        T=self.T if tickets is None else prior(tickets);S=self.S.S
        if len(T)!=self.S.E:raise ValueError('actual shared expert bank')
        try:
            E=Exp2(self.S.bits,T,self.L);d=sum(T);G=[F(0)]*len(T);h=0
            for R in self.D.values():
                logs=R.logs();h+=E.score(logs)[1];X=E.scaled(logs);lo=sum(t*a for t,(a,b) in zip(T,X))
                if not lo:raise Refused('directed shared-prior tangent denominator')
                for i,(a,b) in enumerate(X):G[i]+=F(d*b,lo)
            gap=max(F(0),max(G)-len(self.D));lnlo=ln2_ticks(self.S.bits)[0]
            if not lnlo:raise Refused('positive directed ln2 grid')
            U=h+ceil(gap*S*S/lnlo)
            return min(self.pure_upper,U),tuple(G)
        except REFUSALS:return self.pure_upper,None
