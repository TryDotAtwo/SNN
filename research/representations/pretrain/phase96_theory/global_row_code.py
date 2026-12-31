"""Actual portable row dictionary modes and exact resource signatures.
Generic row byte records are assumed complete semantic records under
the fixed external program/structure prefix. No inferred free rows."""
from dataclasses import dataclass
from collections import Counter
from math import prod,comb
from hashlib import sha256
from latent_capture_factor import uv,cap,Refused
from latent_symbolic_factor import Decode
MODES=('direct','packed','uleb')
def field(w):return uv(len(w))+w
def packed_bytes(n,k):return (n*max(0,k-1).bit_length()+7)//8
def mode_wire(prefix,rows,mode):
    rows=tuple(rows);n=len(rows)
    if type(prefix)!=bytes or not n or any(type(v)!=bytes for v in rows)or mode not in MODES:raise ValueError("actual row code")
    w=bytearray(b'GDC1'+field(prefix)+uv(n)+bytes([MODES.index(mode)]))
    if mode=='direct':return bytes(w)+b''.join(map(field,rows))
    P=tuple(sorted(set(rows)));D={r:i for i,r in enumerate(P)};k=len(P);w+=uv(k)+b''.join(map(field,P))
    if mode=='uleb':return bytes(w)+b''.join(uv(D[r])for r in rows)
    a=(k-1).bit_length();z=0
    for r in reversed(rows):z=(z<<a)|D[r]
    return bytes(w)+z.to_bytes(packed_bytes(n,k),'little')
def canonical(prefix,rows):
    return min((mode_wire(prefix,rows,m)for m in MODES),key=lambda w:(len(w),w))
def read(w,canonical_only=True,max_groups=None):
    if w[:4]!=b'GDC1':raise ValueError("row dictionary code")
    D=Decode(w,4);p=D.field();n=D.u();m=D.byte();cap(max_groups)
    if max_groups is not None and n>max_groups:raise Refused('decoded group count cap')
    if not n or m>=len(MODES):raise ValueError("row dictionary framing")
    mode=MODES[m]
    if mode=='direct':R=tuple(D.field()for _ in range(n))
    else:
        k=D.count();P=tuple(D.field()for _ in range(k))
        if not 1<=k<=n or P!=tuple(sorted(set(P))):raise ValueError("canonical used row dictionary")
        if mode=='uleb':V=tuple(D.u()for _ in range(n))
        else:
            a=(k-1).bit_length();z=0
            for i in range(packed_bytes(n,k)):z|=D.byte()<<(8*i)
            if z>>(a*n):raise ValueError("packed map padding")
            V=tuple((z>>(a*i))&((1<<a)-1)for i in range(n))
        if set(V)!=set(range(k)):raise ValueError("used dictionary index support")
        R=tuple(P[i]for i in V)
    if D.i!=len(w)or mode_wire(p,R,mode)!=w or canonical_only and canonical(p,R)!=w:raise ValueError("canonical row code")
    return p,R,mode
@dataclass(frozen=True)
class Book:
    prefix:bytes
    choices:tuple
    def __post_init__(self):
        R=tuple(tuple(v)for v in self.choices)
        if type(self.prefix)!=bytes or not R or any(not v or len(set(v))!=len(v)or any(type(w)!=bytes for w in v)for v in R):raise ValueError("complete distinct row records per group")
        object.__setattr__(self,'choices',R)
    @property
    def domains(self):return tuple(len(v)for v in self.choices)
    @property
    def n(self):return len(self.choices)
    @property
    def fixed(self):return 4+len(field(self.prefix))+len(uv(self.n))+1
    def rows(self,d):
        if len(d)!=self.n or any(type(j)!=int or not 0<=j<len(v)for v,j in zip(self.choices,d)):raise ValueError("complete row choice")
        return tuple(v[j]for v,j in zip(self.choices,d))
    def wire(self,d,mode=None):
        R=self.rows(d);return canonical(self.prefix,R)if mode is None else mode_wire(self.prefix,R,mode)
    def identity(self):
        b=field(self.prefix)+uv(self.n)+b''.join(uv(len(v))+b''.join(map(field,v))for v in self.choices)
        return sha256(b).hexdigest()
    def allowed(self,D):
        if len(D)!=self.n or any(not v or tuple(v)!=tuple(sorted(set(v)))or any(not 0<=j<len(self.choices[g])for j in v)for g,v in enumerate(D)):raise ValueError("rectangular code choices")
        return tuple(tuple(v)for v in D)
class Policy:
    def __init__(self,B,D,mode):
        self.B=B;self.D=B.allowed(D);self.mode=mode;self.n=B.n;self.fixed=B.fixed
        self.rows=tuple(sorted({B.choices[g][j]for g,v in enumerate(self.D)for j in v}));at={r:i for i,r in enumerate(self.rows)}
        self.id=tuple({j:at[B.choices[g][j]]for j in v}for g,v in enumerate(self.D));self.bytes=tuple(len(field(r))for r in self.rows)
        U=[set()for r in self.rows]
        for g,v in enumerate(self.id):
            for j in set(v.values()):U[j].add(g)
        self.users=tuple(frozenset(v)for v in U);self.kmax=min(self.n,len(self.rows));self.max_entry=sum(self.bytes)
        self.closed_unique=mode=='packed' and all(len(v)==1 for v in self.users)
        self.kind='add'if mode=='direct'or self.closed_unique else mode
        self.extra=len(uv(self.n))+packed_bytes(self.n,self.n)if self.closed_unique else 0
        self.minrow=tuple(min(self.bytes[j]for j in v.values())for v in self.id)
    def zero(self):
        return 0 if self.kind=='add' else ((),0,0)if self.kind=='packed' else ()
    def close(self,U,k,b,E):
        V=[]
        for j in sorted(U):
            if self.users[j]<=E:k+=1;b+=self.bytes[j]
            else:V.append(j)
        return tuple(V),k,b
    def choose(self,s,E,g,j):
        r=self.id[g][j]
        if self.kind=='add':return s+self.bytes[r]
        if self.kind=='packed':
            U,k,b=s;return self.close(set(U)|{r},k,b,E|{g})
        C=Counter(dict(s));C[r]+=1;return tuple(sorted(C.items()))
    def merge(self,x,y,E):
        if self.kind=='add':return x+y
        if self.kind=='packed':return self.close(set(x[0])|set(y[0]),x[1]+y[1],x[2]+y[2],E)
        C=Counter(dict(x));C.update(dict(y));return tuple(sorted(C.items()))
    def required_new(self,U,E):
        # Pairwise disjoint remaining groups' possible row sets, none
        # intersects previously used open rows. Each needs a distinct
        # new dictionary entry. Greedy is a safe lower, not cover optimum.
        V=[]
        for g in range(self.n):
            if g in E:continue
            R=frozenset(self.id[g].values())
            if not R&U:V.append((R,g))
        used=set();k=b=0
        for R,g in sorted(V,key=lambda x:(len(x[0]),min(self.bytes[j]for j in x[0]),x[1])):
            if not R&used:used|=R;k+=1;b+=min(self.bytes[j]for j in R)
        return k,b
    def lower(self,s,E,strong=False):
        if self.kind=='add':return self.fixed+self.extra+s+sum(v for g,v in enumerate(self.minrow)if g not in E)
        if self.kind=='packed':
            U,k,b=s;k+=len(U);b+=sum(self.bytes[j]for j in U)
            if strong:
                q,p=self.required_new(set(U),E);k+=q;b+=p
            return self.fixed+len(uv(k))+b+packed_bytes(self.n,k)
        C=dict(s);k=len(C);b=sum(self.bytes[j]for j in C);m=sum(c*len(uv(i))for i,(j,c)in enumerate(s))
        if strong:
            q,p=self.required_new(set(C),E);k+=q;b+=p
        return self.fixed+len(uv(k))+b+m+self.n-sum(C.values())
    def exact(self,s,E):
        if len(E)!=self.n:raise ValueError("full code signature")
        return self.lower(s,E)
    def dominates(self,a,b):
        # For every common future assignment, final mode bytes <=.
        if self.kind=='add':return a<=b
        if self.kind=='packed':return set(a[0])<=set(b[0])and a[1]<=b[1]and a[2]<=b[2]
        return a==b
    def sigwire(self,s):
        if self.kind=='add':return uv(s)
        if self.kind=='packed':return uv(len(s[0]))+b''.join(map(uv,s[0]))+uv(s[1])+uv(s[2])
        return uv(len(s))+b''.join(uv(j)+uv(c)for j,c in s)
    def upper(self,E):
        # Named number of possible signatures at this eliminated scope;
        # actual state may be far smaller. Never a lower/infeasibility.
        v=prod(len(self.D[g])for g in E)
        if self.kind=='add':return min(v,1+sum(max(self.bytes[j]for j in self.id[g].values())-self.minrow[g]for g in E))
        if self.kind=='packed':
            open0=sum(bool(u&E)and not u<=E for u in self.users);closed=[j for j,u in enumerate(self.users)if u<=E]
            return min(v,(1<<open0)*(len(closed)+1)*(1+sum(self.bytes[j]for j in closed)))
        r=sum(bool(u&E)for u in self.users)
        return 1 if not r else min(v,comb(len(E)+r-1,r-1))
def offered_modes(B,D):
    R={B.choices[g][j]for g,v in enumerate(D)for j in v};k=min(B.n,len(R))
    return ('direct','packed')if k<=256 else MODES
