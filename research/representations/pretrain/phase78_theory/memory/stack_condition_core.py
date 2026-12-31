"""Proper adaptive finite-type raw stack program and common Doob certificate.
Ordered replacement, variable arity by continuation symbols, no hardcoded
opener, closer, numeral or arithmetic semantics.
"""
from fractions import Fraction as F
from dataclasses import dataclass
from collections import defaultdict
from math import prod,gcd,lcm
from functools import reduce
from time import perf_counter
from pretrain_native_lexical_resolvent_20261231 import LU
class Refused(RuntimeError):pass
def uv(x):
    if type(x)!=int or x<0:raise ValueError("unsigned")
    b=bytearray()
    while x>=128:b.append((x&127)|128);x>>=7
    b.append(x);return bytes(b)
def frac(x):
    if type(x)==int or isinstance(x,F):return F(x)
    raise ValueError("explicit rational")
def pq(q):
    q=frac(q)
    if q<0:raise ValueError("nonnegative")
    return uv(q.numerator)+uv(q.denominator)
def prim(v):
    v=tuple(map(frac,v))
    if any(x<0 for x in v)or not any(v):raise ValueError("row")
    D=lcm(*(x.denominator for x in v));a=tuple(int(x*D)for x in v);g=reduce(gcd,a)
    return tuple(x//g for x in a)
@dataclass(frozen=True,order=True)
class Choice:
    token:bytes
    push:tuple
    tickets:int
    def __post_init__(self):
        if type(self.token)!=bytes or not self.token or type(self.tickets)!=int or self.tickets<=0:raise ValueError("nonempty raw token/positive tickets")
        object.__setattr__(self,'push',tuple(self.push))
def row(R,n):
    d=defaultdict(int)
    for c in R:
        if not isinstance(c,Choice)or any(type(i)!=int or not 0<=i<n for i in c.push):raise ValueError("stack symbol")
        d[c.token,c.push]+=c.tickets
    if not d:raise ValueError("empty prototype")
    g=reduce(gcd,d.values())
    return tuple(Choice(w,s,t//g)for (w,s),t in sorted(d.items()))
@dataclass(frozen=True)
class Router:
    """Finite causal raw byte router. More general history-adapted policies
    share the proof but not this standalone finite-state wire."""
    T:tuple
    use:tuple
    start:int=0
    def __post_init__(self):
        T=tuple(tuple(r)for r in self.T);U=tuple(tuple(r)for r in self.use)
        if not T or len(T)!=len(U)or type(self.start)!=int or not 0<=self.start<len(T)or any(len(r)!=256 or any(type(x)!=int or not 0<=x<len(T)for x in r)for r in T):raise ValueError("router")
        object.__setattr__(self,'T',T);object.__setattr__(self,'use',U)
@dataclass(frozen=True)
class Program:
    roots:tuple
    rows:tuple # type -> prototype -> normalized integer Choice row
    router:Router
    def __post_init__(self):
        n=len(self.rows);r=tuple(self.roots)
        if not n or any(type(i)!=int or not 0<=i<n for i in r):raise ValueError("stack root")
        R=tuple(tuple(row(v,n)for v in A)for A in self.rows)
        if any(not v for v in R)or any(len(u)!=n or any(type(j)!=int or not 0<=j<len(R[i])for i,j in enumerate(u))for u in self.router.use):raise ValueError("prototype router")
        object.__setattr__(self,'rows',R);object.__setattr__(self,'roots',r)
    @property
    def n(self):return len(self.rows)
    def probs(self,a,r):
        R=self.rows[a][r];z=sum(c.tickets for c in R)
        return tuple(F(c.tickets,z)for c in R)
    def wire(self):
        w=bytearray(b'SPG1'+uv(self.n)+uv(len(self.roots)))
        for i in self.roots:w+=uv(i)
        for A in self.rows:
            w+=uv(len(A))
            for R in A:
                w+=uv(len(R))
                for c in R:
                    w+=uv(len(c.token))+c.token+uv(len(c.push))
                    for i in c.push:w+=uv(i)
                    w+=uv(c.tickets)
        T=self.router;w+=uv(len(T.T))+uv(T.start)
        for R,U in zip(T.T,T.use):
            # Exact byte-price comparator: dense or any default sparse row.
            opts=[b'\0'+b''.join(uv(x)for x in R)]
            for d in set(R):
                S=[(c,v)for c,v in enumerate(R)if v!=d]
                opts.append(b'\1'+uv(d)+uv(len(S))+b''.join(bytes([c])+uv(v)for c,v in S))
            w+=min(opts,key=lambda z:(len(z),z))
            for j in U:w+=uv(j)
        return bytes(w)
    @classmethod
    def load(cls,w):
        if w[:4]!=b'SPG1':raise ValueError("program tag")
        D=Decode(w,4);n=D.u()
        if not n or n>len(w):raise ValueError("types")
        roots=tuple(D.u()for _ in range(D.count()));R=[]
        for _ in range(n):
            A=[]
            for _ in range(D.count()):
                v=[]
                for _ in range(D.count()):
                    s=D.field();p=tuple(D.u()for _ in range(D.count()));t=D.u();v.append(Choice(s,p,t))
                A.append(tuple(v))
            R.append(tuple(A))
        k=D.count();start=D.u();T=[];U=[]
        for _ in range(k):
            mode=D.byte()
            if mode==0:r=tuple(D.u()for _ in range(256))
            elif mode==1:
                d=D.u();v=[d]*256;last=-1
                for _ in range(D.count()):
                    c=D.byte();j=D.u()
                    if c<=last or j==d:raise ValueError("router sparse")
                    last=c;v[c]=j
                r=tuple(v)
            else:raise ValueError("router mode")
            T.append(r);U.append(tuple(D.u()for _ in range(n)))
        P=cls(roots,tuple(R),Router(tuple(T),tuple(U),start))
        if D.i!=len(w)or P.wire()!=w:raise ValueError("canonical program")
        return P
class Decode:
    def __init__(self,w,i=0):self.w=w;self.i=i
    def byte(self):
        if self.i>=len(self.w):raise ValueError("truncated")
        q=self.w[self.i];self.i+=1;return q
    def u(self):
        b=self.i;x=0;k=0
        while True:
            q=self.byte();x|=(q&127)<<k
            if q<128:break
            k+=7
        if uv(x)!=self.w[b:self.i]:raise ValueError("canonical unsigned")
        return x
    def count(self):
        n=self.u()
        if n>len(self.w):raise ValueError("record count")
        return n
    def field(self):
        n=self.count();i=self.i;self.i+=n
        if self.i>len(self.w):raise ValueError("field")
        return self.w[i:self.i]
    def q(self):
        a,b=self.u(),self.u()
        if not b:raise ValueError("denominator")
        f=F(a,b)
        if f.numerator!=a or f.denominator!=b:raise ValueError("primitive rational")
        return f
def qstack(q,s):return prod((q[i]for i in s),start=F(1))
def transform(P,q):
    q=tuple(map(frac,q))
    if len(q)!=P.n or any(not 0<x<=1 for x in q):raise ValueError("positive common q")
    R=[]
    for a,A in enumerate(P.rows):
        B=[]
        for j,r in enumerate(A):
            p=P.probs(a,j);z=tuple(x*qstack(q,c.push)/q[a]for x,c in zip(p,r))
            if sum(z)!=1:raise ValueError("prototype harmonic equation")
            t=prim(z);B.append(tuple(Choice(c.token,c.push,w)for c,w in zip(r,t)))
        R.append(tuple(B))
    return Program(P.roots,tuple(R),P.router)
def moments(P,toll='calls'):
    if toll not in('calls','bytes'):raise ValueError("declared positive reward")
    M=[];T=[]
    for a,A in enumerate(P.rows):
        R=[];S=[]
        for j,row0 in enumerate(A):
            z=[F(0)]*P.n;t=F(0)
            for p,c in zip(P.probs(a,j),row0):
                t+=p*(1 if toll=='calls'else len(c.token))
                for k in c.push:z[k]+=p
            R.append(tuple(z));S.append(t)
        M.append(tuple(R));T.append(tuple(S))
    return tuple(M),tuple(T)
def dot(a,b):return sum((x*y for x,y in zip(a,b)),F(0))
def verify(P,h,toll='calls'):
    h=tuple(map(frac,h));M,T=moments(P,toll)
    if len(h)!=P.n or any(x<=0 for x in h):raise ValueError("positive potential")
    return all(h[a]>=t+dot(r,h)for a,A in enumerate(M)for r,t in zip(A,T[a]))
def uniform(P,toll='calls',max_policies=None):
    """Exact finite policy iteration for least additive uniform witness.
    Failure certificate is one unstable rectangular stationary policy,
    not necessarily actual router nontermination."""
    if max_policies is not None and(type(max_policies)!=int or max_policies<0):raise ValueError("policy cap")
    M,T=moments(P,toll);n=P.n;policy=(0,)*n;seen=set();ops=0;t0=perf_counter()
    while True:
        if max_policies is not None and len(seen)>=max_policies:return None,dict(status='unresolved policy cap',policies=len(seen),scalar_ops=ops,seconds=perf_counter()-t0)
        if policy in seen:raise ArithmeticError("policy cycle")
        seen.add(policy)
        A=tuple(tuple(F(i==j)-M[i][r][j]for j in range(n))for i,r in enumerate(policy));b=tuple(T[i][r]for i,r in enumerate(policy))
        try:L=LU(A);h=L.solve(b);ops+=L.factor_ops+L.solve_ops
        except ArithmeticError:return None,dict(status='no uniform additive witness',bad_policy=policy,reason='singular',policies=len(seen),scalar_ops=ops,seconds=perf_counter()-t0)
        if any(x<=0 for x in h):
            return None,dict(status='no uniform additive witness',bad_policy=policy,reason='nonpositive unique policy solution',policies=len(seen),scalar_ops=ops,seconds=perf_counter()-t0)
        if any(h[i]!=b[i]+dot(M[i][r],h)for i,r in enumerate(policy)):raise ArithmeticError("policy solve")
        W=[]
        for i,A in enumerate(M):
            v=tuple(T[i][j]+dot(x,h)for j,x in enumerate(A));m=max(v);j=v.index(m)
            W.append(j if m>h[i]else policy[i])
        W=tuple(W)
        if W==policy:
            if not verify(P,h,toll):raise ArithmeticError("uniform certificate")
            return h,dict(status='least uniform additive witness',policy=policy,policies=len(seen),scalar_ops=ops,seconds=perf_counter()-t0)
        policy=W
def pack_direct(P,h):
    h=tuple(map(frac,h))
    if not verify(P,h):raise ValueError("uniform call drift")
    w=P.wire();return b'SPD1'+uv(len(w))+w+b''.join(map(pq,h))
def pack_factored(P,q,h):
    q=tuple(map(frac,q));Q=transform(P,q);h=tuple(map(frac,h))
    if not verify(Q,h):raise ValueError("uniform transformed call drift")
    w=P.wire();return b'SPQ1'+uv(len(w))+w+b''.join(map(pq,q))+b''.join(map(pq,h))
def load(w):
    if w[:4]not in(b'SPD1',b'SPQ1'):raise ValueError("stack model tag")
    D=Decode(w,4);P=Program.load(D.field());q=tuple(D.q()for _ in range(P.n))if w[:4]==b'SPQ1'else None
    h=tuple(D.q()for _ in range(P.n));Q=P if q is None else transform(P,q)
    if D.i!=len(w)or(w!=pack_direct(P,h)if q is None else w!=pack_factored(P,q,h)):raise ValueError("canonical certified model")
    return Q,h
def choose(P,q,h):
    q=tuple(map(frac,q));h=tuple(map(frac,h));A=pack_factored(P,q,h);Q=transform(P,q);B=pack_direct(Q,h)
    w=min((A,B),key=lambda x:(len(x),x))
    return w,Q,dict(factored_bytes=len(A),direct_bytes=len(B),selected=w[:4].decode())
