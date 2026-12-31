"""Proper infinite byte renewal, arbitrary exact microchart, C=1
event-sparse aggregate/probe compiler. Frozen raw base shared over histories.
Uses only the observed prefix; no delimiter-selected address space.
"""
from fractions import Fraction as F
from collections import defaultdict
from functools import lru_cache
from itertools import product
from math import prod
from pretrain_architecture_latent_raw_object_20261231 import LRM,STOP,RAW,NEW,READ,put,get,Counts

class LRP(LRM):
    def available(self,M):
        return (RAW,)+((NEW,) if len(M)<self.C else ())+((READ,) if M else ())
    def pack(self):
        # LRP1 omits the unobservable STOP ticket; reconstruct canonical one.
        raw=super().pack();k=4;L,k=get(raw,k);k+=L
        for _ in range(3):_,k=get(raw,k)
        k+=1;assert self.actions[0]==raw[k]==1
        return b'LRP1'+raw[4:k]+raw[k+1:]
    @classmethod
    def unpack(cls,cp):
        assert cp[:4]==b'LRP1';k=4;L,k=get(cp,k);k+=L
        for _ in range(3):_,k=get(cp,k)
        k+=1;m=LRM.unpack(b'LRM1'+cp[4:k]+b'\1'+cp[k:])
        m.__class__=cls;assert m.pack()==cp;return m

class Jet:
    """Expectation semiring: (mass, unnormalized additive event moments).
    Small exact control/gradient path, not physical large-FIT backend."""
    __slots__=('p','c')
    def __init__(self,p,c=()):self.p=F(p);self.c=dict(c)
    def __hash__(self):return hash((self.p,frozenset(self.c.items())))
    def __eq__(self,o):return isinstance(o,Jet) and self.p==o.p and self.c==o.c
    @staticmethod
    def asj(x):return x if isinstance(x,Jet) else Jet(x)
    def __bool__(self):return bool(self.p)
    def __add__(self,y):
        y=self.asj(y);z=defaultdict(F,self.c)
        for k,v in y.c.items():z[k]+=v
        return Jet(self.p+y.p,z)
    __radd__=__add__
    def __mul__(self,y):
        y=self.asj(y)
        if not self.p or not y.p:return Jet(0)
        z=defaultdict(F)
        for k,v in self.c.items():z[k]+=v*y.p
        for k,v in y.c.items():z[k]+=v*self.p
        return Jet(self.p*y.p,z)
    __rmul__=__mul__

class C:
    def __init__(self,m,moments):self.m=m;self.moment=moments
    def e(self,p,*k):
        p=F(p);return Jet(p,{k:p} if k and p else {}) if self.moment else p
    def act(self,M,i):
        A=self.m.available(M);assert i in A
        return self.e(F(self.m.actions[i],sum(self.m.actions[j] for j in A)),'act',i,sum(1<<j for j in A))
    def addr(self,M,j):return self.e(self.m.addr(M,j),'addr',j,len(M))
    def n(self,x):return self.e(self.m.prob_byte(self.m.name,x),'name',self.m.id(x))
    def nh(self,s):return self.e(F(self.m.name_stop if s else self.m.D-self.m.name_stop,self.m.D),'nlen',int(not s))
    def pi(self,i):return self.e(F(self.m.prior[i],self.m.D),'prior',i)
    def p(self,i,x):return self.e(self.m.prob_byte(self.m.payload[i],x),'pay',i,self.m.id(x))
    def ph(self,i,s):return self.e(F(self.m.payload_stop[i] if s else self.m.D-self.m.payload_stop[i],self.m.D),'plen',i,int(not s))
    def k(self,h,j):return self.e(F(self.m.keep[h] if j else self.m.D-self.m.keep[h],self.m.D),'keep',h,j)
    def release(self,M,touch):
        for K,_,flags in self.m.release(M,touch):yield K,prod(self.k(h,j) for h,j in flags)

def result(z,m,**kw):
    p=z.p if isinstance(z,Jet) else F(z)
    assert 0<=p<=1
    if isinstance(z,Jet) and p:kw['moments']={k:v/p for k,v in z.c.items() if v}
    return dict(status='exact',mass=p,**kw)

def to_counts(m,moments):
    c=Counts(m)
    for k,v in moments.items():
        a,*j=k
        if a=='act':c.choice(*j,v)
        elif a=='addr':
            i,l=j;c.addr[i]+=v;c.addr_avail[(1<<l)-1]+=v
        elif a=='name':c.name[j[0]]+=v
        elif a=='nlen':c.nlen[j[0]]+=v
        elif a=='prior':c.prior[j[0]]+=v
        elif a=='pay':c.payload[j[0]][j[1]]+=v
        elif a=='plen':c.plen[j[0]][j[1]]+=v
        elif a=='keep':c.keep[j[0]][j[1]]+=v
        else:raise ValueError(a)
    return c

def add(D,k,v):
    if v:D[k]=D.get(k,0)+v

def plain(m,w,base=None,moments=False,max_states=None,max_edges=None):
    """Full microphase exact reference for arbitrary C. Final horizon
    BEFORE all epsilon decisions: future hazards/labels are unobserved."""
    assert isinstance(m,LRP);w=bytes(w);c=C(m,moments)
    base=(F(1,256),)*len(w) if base is None else tuple(map(F,base));assert len(base)==len(w) and all(0<=x<=1 for x in base)
    B={():c.e(1)};N={};P={};K={};D={};ns=1;ne=0;mx=1
    if max_states is not None and max_states<1:return {'status':'unresolved_cap'}
    for t,x in enumerate(w):
        b={};n={};p={};k={};d={};ne0=ne
        def push(T,key,v):
            nonlocal ne
            if not v:return
            ne+=1
            if max_edges is not None and ne>max_edges:raise OverflowError
            add(T,key,v)
        def arrived(R,rem,i,v):
            if rem:push(k,(R,rem,i),v)
            elif i<0:push(d,R,v)
            else:push(p,(R,i),v)
        try:
            for (M,s),v in N.items():
                push(n,(M,s+bytes([x])),v*c.nh(False)*c.n(x))
                for j in range(m.r):
                    o=(s,j if m.persistent else 0)
                    push(P,((o,)+M,j),v*c.nh(True)*c.pi(j))
            for R,v in D.items():
                for j in range(m.r):push(P,(R,j),v*c.pi(j))
            for (R,j),v in P.items():
                push(p,(R,j),v*c.ph(j,False)*c.p(j,x))
                for M,q in c.release(R,True):push(B,M,v*c.ph(j,True)*q)
            for M,v in B.items():
                A=m.available(M)
                for R,q in c.release(M,False):push(b,R,v*c.act(M,RAW)*base[t]*q)
                if NEW in A:push(n,(M,bytes([x])),v*c.act(M,NEW)*c.n(x))
                if READ in A:
                    for j,o in enumerate(M):
                        s,i0=o
                        if s[0]==x:
                            R=(o,)+M[:j]+M[j+1:]
                            arrived(R,s[1:],i0 if m.persistent else -1,v*c.act(M,READ)*c.addr(M,j))
            for (R,s,i),v in K.items():
                if x==s[0]:arrived(R,s[1:],i,v)
        except OverflowError:return dict(status='unresolved_cap',states=ns,edges=ne0)
        B,N,P,K,D=b,n,p,k,d
        z=sum(map(len,(B,N,P,K,D)));ns+=z;mx=max(mx,z)
        if max_states is not None and ns>max_states:return dict(status='unresolved_cap',states=ns,edges=ne)
    return result(sum((sum(q.values()) for q in (B,N,P,K,D)),0),m,states=ns,edges=ne,peak_layer=mx)

def mv(A,v):return tuple(sum(a*x for a,x in zip(row,v) if a and x) for row in A)
def mm(A,B):
    return tuple(tuple(sum(A[i][k]*B[k][j] for k in range(len(A)) if A[i][k] and B[k][j]) for j in range(len(A))) for i in range(len(A)))
def vv(a,b):return tuple(x+y for x,y in zip(a,b))
class Tree:
    """Ordered nonnegative common transfer; exact even singular/reset rows."""
    def __init__(self,A,mul,identity):
        self.mul=mul;self.I=identity;self.n=1<<max(0,(len(A)-1).bit_length())
        self.T=[identity]*(2*self.n);self.T[self.n:self.n+len(A)]=A
        for i in range(self.n-1,0,-1):self.T[i]=mul(self.T[2*i+1],self.T[2*i])
    def range(self,l,r):
        a=b=self.I;l+=self.n;r+=self.n
        while l<r:
            if l&1:a=self.mul(self.T[l],a);l+=1
            if r&1:r-=1;b=self.mul(b,self.T[r])
            l//=2;r//=2
        return self.mul(b,a)

def simple_index(w):
    """Reference support index O(N^3) substring tests on short fixtures.
    Production index: nonoverlap()/suffix_matches() in separate source."""
    n=len(w);L=[];R=[]
    for t in range(n):
        L.append(max((l for l in range(1,n-t+1) if w[t:t+l] in w[:t]),default=0))
        R.append(max((l for l in range(1,n-t+1) if w[t:t+l] in w[t+l:]),default=0))
    tail={a:tuple(d for d in range(1,(n-a-1)//2+1) if w[a:a+d]==w[n-d:]) for a in range(n)}
    return L,R,tail

def lazy_one(m,w,base=None,moments=False,index=None,max_events=None,max_cells=None,max_incidence=None):
    """Exact C=1 event-sparse replay, all raw names including arbitrarily
    long no-full-read ones. Index built from observed prefix for scoring
    only, not an online hard mask. Reference Fraction/Jet, not FIT-scale."""
    assert isinstance(m,LRP) and m.C==1;w=bytes(w);n=len(w);c=C(m,moments)
    base=(F(1,256),)*n if base is None else tuple(map(F,base));assert len(base)==n and all(0<=x<=1 for x in base)
    if n==0:return result(c.e(1),m,events=0,features=0)
    L,R,tail=simple_index(w) if index is None else index
    assert len(L)==len(R)==n
    J=sum(map(int,L))+sum(map(int,R))+sum(len(ds) for ds in tail.values())
    if max_incidence is not None and J>max_incidence:return dict(status='unresolved_cap',incidence=J)
    nb=m.r if m.persistent else 1;r=m.r;Q=nb+r;dim=Q+1
    named=2*(1<<max(0,(n-1).bit_length()))*(dim*dim+1)+n
    if max_cells is not None and named>max_cells:return dict(status='unresolved_cap',cells=named)
    Z=(0,)*dim;I=tuple(tuple(int(i==j) for j in range(dim)) for i in range(dim));occ=((b'X',0),)
    ar=c.act(occ,RAW);ac=c.act(occ,READ)*c.addr(occ,0);a0=c.act((),RAW);an=c.act((),NEW)
    h=c.nh(True);g=c.nh(False);pi=tuple(c.pi(i) for i in range(r))
    pstop=tuple(c.ph(i,True) for i in range(r));pk=tuple(x*c.k(1,1) for x in pstop);pd=tuple(x*c.k(1,0) for x in pstop)
    k0=c.k(0,0);k1=c.k(0,1);birth=tuple(h*z for z in pi)
    bi=tuple(i if m.persistent else 0 for i in range(r))
    fc=[g*c.n(x) for x in w];nc=[c.n(x) for x in w]
    def eff(v):
        P=tuple(v[nb+i]+v[Q]*birth[i] for i in range(r));B=list(v[:nb])
        for i in range(r):B[bi[i]]+=P[i]*pk[i]
        return tuple(B),P
    matrices=[]
    for t,x in enumerate(w):
        a=ar*base[t]*k1;u=tuple(c.ph(i,False)*c.p(i,x) for i in range(r));A=[[0]*dim for _ in range(dim)]
        for j in range(nb):A[j][j]=a
        for i in range(r):
            p=nb+i;b=bi[i]
            A[b][p]=a*pk[i];A[b][Q]+=a*pk[i]*birth[i]
            A[p][p]=u[i];A[p][Q]=u[i]*birth[i]
        A[Q][Q]=fc[t];matrices.append(tuple(map(tuple,A)))
    # Named slots only; exact fallback plain available to caller.
    MT=Tree(matrices,mm,I);NT=Tree(fc,lambda a,b:a*b,1)
    starts=[[] for _ in range(n)];entries=[[] for _ in range(n)];queries={}
    for a in range(n):
        for l in range(1,int(R[a])+1):
            if a+l<n:starts[a+l].append(a)
        for d in tail.get(a,()):
            entries[a+d+1].append((a,d));queries[n-d]=d
    launch=[0]*n;events=0;features={}
    def touch(k,t,delta=Z):
        nonlocal events
        events+=1
        if max_events is not None and events>max_events:raise OverflowError
        u,v=features.get(k,(t,Z))
        if u<t:v=mv(MT.range(u,t),v)
        v=vv(v,delta);features[k]=(t,v)
        if max_cells is not None and named+len(features)*dim>max_cells:raise OverflowError
        return v
    def injectP(vs):return (0,)*nb+tuple(vs)+(0,)
    def injectQ(v):return (0,)*Q+(v,)
    def capture(a,t):
        assert a<t
        return launch[a]*nc[a]*NT.range(a+1,t)
    pend=defaultdict(list);pending=0;agg=Z;empty=c.e(1)
    try:
        for t,x in enumerate(w):
            for s,vs,ds in pend.pop(t,()):
                v=injectP(vs);agg=vv(agg,v);touch(s,t,v)
                for d in ds:touch(d,t,v)
            # Only names with a future full match require explicit feature.
            for a in starts[t]:
                v=capture(a,t)
                if v:touch(w[a:t],t,injectP(tuple(v*e for e in birth)))
            # All other names still included in aggregate and tail probes.
            for a,d in entries[t]:
                v=capture(a,t)
                if v:touch(d,t,injectQ(v))
            B,P=eff(agg)
            free=empty+sum(v*p for v,p in zip(P,pd))
            launch[t]=free*an
            empty=free*a0*base[t]+sum(B)*ar*base[t]*k0
            # READ: exact matching spelling; fixed copy delay until arrival.
            for l in range(1,int(L[t])+1):
                s=w[t:t+l];e=t+l
                if s not in features:continue
                bv,_=eff(touch(s,t))
                if not sum(bv):continue
                if e==n:pending+=sum(bv)*ac;continue
                vs=tuple(bv[i]*ac for i in range(r)) if m.persistent else tuple(bv[0]*ac*g for g in pi)
                ds=tuple(d for d in tail.get(t,()) if d<l and e<=n-d)
                pend[e].append((s,vs,ds))
            if t in queries:
                d=queries[t]
                if d in features:
                    bv,_=eff(touch(d,t));pending+=sum(bv)*ac
            agg=vv(mv(matrices[t],agg),injectQ(launch[t]*nc[t]))
        assert not pend
    except OverflowError:return dict(status='unresolved_cap',events=events,cells=named+len(features)*dim)
    return result(empty+sum(agg)+pending,m,events=events,features=len(features),cells=named+len(features)*dim)

