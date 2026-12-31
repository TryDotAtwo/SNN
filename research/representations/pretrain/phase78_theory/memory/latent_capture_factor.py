"""Exact sparse factors and resource-aware contraction for latent
causal private memory. Integer variable/value IDs, nonnegative exact
rational weights. Domain cardinalities are explicit; no free variable.
"""
from fractions import Fraction as F
from dataclasses import dataclass
from collections import defaultdict
from itertools import product
from math import prod
from stack_condition_core import uv,pq,frac,Refused
Y=0;STOP=256
def cap(x):
    if x is not None and(type(x)!=int or x<0):raise ValueError("cap")
    return x
class Work:
    def __init__(self,max_pairs=None,max_records=None):
        self.pcap=cap(max_pairs);self.rcap=cap(max_records);self.pairs=self.projected=self.rows_read=self.peak_records=self.plans=self.direct=self.elimination=self.compact=0
    def pair(self):
        if self.pcap is not None and self.pairs>=self.pcap:raise Refused("matching pair operation cap")
        self.pairs+=1
    def records(self,n):
        if self.rcap is not None and n>self.rcap:raise Refused("factor record cap")
        self.peak_records=max(self.peak_records,n)
    def report(self):return dict(matching_pairs=self.pairs,projected_records=self.projected,indexed_records=self.rows_read,peak_factor_records=self.peak_records,
        planned_contractions=self.plans,direct=self.direct,elimination=self.elimination,compacted_components=self.compact)
@dataclass(frozen=True)
class Factor:
    scope:tuple
    rows:tuple
    def __post_init__(self):
        s=tuple(self.scope);d=defaultdict(F)
        if tuple(sorted(set(s)))!=s or any(type(v)!=int or v<0 for v in s):raise ValueError("ordered distinct scope")
        for x,p in self.rows:
            x=tuple(x);p=frac(p)
            if len(x)!=len(s)or any(type(v)!=int or v<0 for v in x)or p<0:raise ValueError("factor row")
            if p:d[x]+=p
        object.__setattr__(self,'scope',s);object.__setattr__(self,'rows',tuple(sorted(d.items())))
    @classmethod
    def make(cls,s,D):return cls(tuple(s),tuple(D.items()))
    @classmethod
    def one(cls,p=F(1)):return cls((),(((),p),))
    def check(self,dom):
        if any(v not in dom for v in self.scope)or any(any(x>=dom[v]for v,x in zip(self.scope,r))for r,p in self.rows):raise ValueError("factor domain")
    def wire(self):
        return uv(len(self.scope))+b''.join(map(uv,self.scope))+uv(len(self.rows))+b''.join(b''.join(map(uv,x))+pq(p)for x,p in self.rows)
    def scale(self,z):
        z=frac(z)
        if z==1:return self
        return Factor(self.scope,tuple((x,p*z)for x,p in self.rows))
    def condition(self,v,x):
        if v not in self.scope:return self
        i=self.scope.index(v);s=self.scope[:i]+self.scope[i+1:]
        return Factor(s,tuple((r[:i]+r[i+1:],p)for r,p in self.rows if r[i]==x))
    def rename(self,D):
        s=tuple(D.get(v,v)for v in self.scope)
        if len(set(s))!=len(s):raise ValueError("noninjective rename")
        i=tuple(sorted(range(len(s)),key=s.__getitem__))
        return Factor(tuple(s[j]for j in i),tuple((tuple(x[j]for j in i),p)for x,p in self.rows))
    def mass(self):
        if self.scope:raise ValueError("not scalar")
        return sum(p for x,p in self.rows)
def join(A,B,W):
    if not A.scope:return B.scale(A.mass())
    if not B.scope:return A.scale(B.mass())
    s=tuple(sorted(set(A.scope)|set(B.scope)));shared=tuple(sorted(set(A.scope)&set(B.scope)))
    if len(A.rows)>len(B.rows):A,B=B,A
    i=tuple(A.scope.index(v)for v in shared);j=tuple(B.scope.index(v)for v in shared);a={v:k for k,v in enumerate(A.scope)};b={v:k for k,v in enumerate(B.scope)}
    P=tuple((0,a[v])if v in a else(1,b[v])for v in s);D=defaultdict(list);R={}
    W.rows_read+=len(A.rows)+len(B.rows)
    for x,p in A.rows:D[tuple(x[k]for k in i)].append((x,p))
    for y,q in B.rows:
        for x,p in D.get(tuple(y[k]for k in j),()):
            W.pair();z=tuple((x,y)[k][v]for k,v in P)
            # For given union assignment a unique pair of input rows.
            if z in R:raise RuntimeError("join uniqueness")
            W.records(len(R)+1);R[z]=p*q
    return Factor.make(s,R)
def project(A,keep,W):
    keep=set(keep);s=tuple(v for v in A.scope if v in keep)
    if s==A.scope:return A
    ix=tuple(A.scope.index(v)for v in s);D=defaultdict(F)
    for x,p in A.rows:
        W.projected+=1;k=tuple(x[i]for i in ix)
        if k not in D:W.records(len(D)+1)
        D[k]+=p
    return Factor.make(s,D)
def group_factors(Fs):
    """Exact structural connected components. Scalar factors separate."""
    groups=[];scalars=[]
    for f in Fs:
        if not f.scope:scalars.append(f);continue
        V=set(f.scope);G=[f];remain=[]
        for s,A in groups:
            if V&s:V|=s;G.extend(A)
            else:remain.append((s,A))
        # Existing groups disjoint, so one traversal sufficient.
        remain.append((V,G));groups=remain
    groups.sort(key=lambda p:tuple(sorted(p[0])))
    return tuple((tuple(sorted(s)),tuple(sorted(A,key=Factor.wire)))for s,A in groups),tuple(scalars)
def forecast_join(A,B,dom):
    s=tuple(sorted(set(A[0])|set(B[0])));work=A[1]*B[1];r=min(work,prod(dom[v]for v in s));return(s,r),work
def make_plan(Fs,keep,dom,eliminate):
    """Structural cardinality upper; not actual CPU or limb prediction."""
    P={i:(f.scope,len(f.rows))for i,f in enumerate(Fs)};N=len(Fs);ops=[];work=0;peak=max((x[1]for x in P.values()),default=0)
    def combine(ids):
        nonlocal N,work,peak
        ids=list(ids)
        while len(ids)>1:
            a,b=min(((a,b)for i,a in enumerate(ids)for b in ids[i+1:]),key=lambda q:(forecast_join(P[q[0]],P[q[1]],dom)[1],forecast_join(P[q[0]],P[q[1]],dom)[0][1],q))
            z,c=forecast_join(P[a],P[b],dom);work+=c;peak=max(peak,z[1]);ops.append(('j',a,b,N));P[N]=z;del P[a];del P[b];ids=[i for i in ids if i not in(a,b)]+[N];N+=1
        return ids[0]
    V=set().union(*(set(x[0])for x in P.values()))-set(keep)
    if eliminate:
        while V:
            def price(v):
                A=[x for x in P.values()if v in x[0]];r=prod(x[1]for x in A);S=set().union(*(set(x[0])for x in A));return min(r,prod(dom[i]for i in S)),r,v
            v=min(V,key=price);V.remove(v);j=combine(i for i,x in P.items()if v in x[0]);s,r=P[j];s=tuple(i for i in s if i!=v);r=min(r,prod(dom[i]for i in s));ops.append(('p',j,s,N));del P[j];P[N]=(s,r);N+=1
    j=combine(P);s,r=P[j];joint=j
    if set(s)!=set(keep):
        s=tuple(i for i in s if i in keep);ops.append(('p',j,s,N));j=N
    return dict(ops=ops,out=j,full_joint=joint if not eliminate else None,pair_upper=work,peak_upper=peak,kind='eliminate'if eliminate else'direct')
def contract(Fs,keep,dom,W):
    Fs=tuple(Fs);keep=tuple(sorted(keep))
    if not Fs:
        if keep:raise ValueError("free variable")
        return Factor.one(),None
    S=set().union(*(set(f.scope)for f in Fs))
    if not set(keep)<=S:raise ValueError("free retained variable")
    A=make_plan(Fs,keep,dom,False);B=make_plan(Fs,keep,dom,True);W.plans+=2
    # Feasible named upper first, robust structural cost; if both
    # forecasts exceed explicit cap, a capped sparse attempt may
    # still fit (not proof of infeasibility).
    def price(P):
        ok=(W.rcap is None or P['peak_upper']<=W.rcap)and(W.pcap is None or W.pairs+P['pair_upper']<=W.pcap)
        return (not ok,P['pair_upper'],P['peak_upper'],P['kind']!='direct')
    P=min((A,B),key=price);W.direct+=P['kind']=='direct';W.elimination+=P['kind']=='eliminate';D={i:f for i,f in enumerate(Fs)};J=None
    for op,a,b,o in P['ops']:
        if op=='j':D[o]=join(D.pop(a),D.pop(b),W)
        else:
            if a==P['full_joint']:J=D[a]
            D[o]=project(D.pop(a),b,W)
    f=D[P['out']]
    if P['full_joint']==P['out']:J=f
    return f,J
class State:
    """Normalized product of exact connected-component factors.
    Public use via normalize/points; direct constructor is trusted
    internal normalized groups, not arbitrary external probability law.
    No claim component graph gives maximal probabilistic factorization."""
    def __init__(self,dom,groups):
        self.dom=dict(dom);self.groups=tuple(sorted(((tuple(s),tuple(sorted(A,key=Factor.wire)))for s,A in groups),key=lambda p:p[0]))
        if any(type(v)!=int or v<=0 or type(n)!=int or n<1 for v,n in self.dom.items()):raise ValueError("private domain")
        V=set()
        for s,A in self.groups:
            if V&set(s):raise ValueError("overlap components")
            V.update(s)
            if set(s)!=set().union(*(set(f.scope)for f in A)):raise ValueError("component scope")
            for f in A:f.check(self.dom)
        if V!=set(self.dom):raise ValueError("free private variable")
    @classmethod
    def normalize(cls,dom,Fs,W):
        A,S=group_factors(Fs);m=prod((f.mass()for f in S),start=F(1));G=[]
        if not m:return None,F(0)
        for s,R in A:
            # Query mass; direct contraction may already have prepared
            # joint factor. Compare actual physical factor wire only
            # when this exact alternative is already available.
            n,j=contract(R,(),dom,W);z=n.mass()
            if not z:return None,F(0)
            m*=z;T=(R[0].scale(1/z),)+R[1:];T=tuple(sorted(T,key=Factor.wire))
            if j is not None:
                j=j.scale(1/z)
                def groupprice(A):return len(uv(len(A)))+sum(len(uv(len(f.wire())))+len(f.wire())for f in A)
                if groupprice((j,))<groupprice(T):T=(j,);W.compact+=1
            G.append((s,T))
        return cls(dom,tuple(G)),m
    @classmethod
    def points(cls,values,dom,W):
        if set(values)!=set(dom):raise ValueError("initial private values")
        s,z=cls.normalize(dom,tuple(Factor((v,),(((x,),F(1)),))for v,x in values.items()),W)
        if z!=1:raise RuntimeError("point normalization")
        return s
    def wire(self):
        return b'LCS1'+uv(len(self.dom))+b''.join(uv(v)+uv(n)for v,n in sorted(self.dom.items()))+uv(len(self.groups))+b''.join(uv(len(A))+b''.join(uv(len(f.wire()))+f.wire()for f in A)for s,A in self.groups)
    def touched(self,V):
        v=set(V);return tuple((s,A)for s,A in self.groups if v&set(s)),tuple((s,A)for s,A in self.groups if not v&set(s))
    def marginal(self,vars,W):
        vars=tuple(sorted(set(vars)))
        if not set(vars)<=set(self.dom):raise ValueError("private read")
        A,B=self.touched(vars);F0=[]
        for s,R in A:
            f,_=contract(R,set(s)&set(vars),self.dom,W);F0.append(f)
        f,_=contract(F0,vars,self.dom,W)
        return f
    def expand_domains(self,D):
        if set(D)!=set(self.dom)or any(D[v]<n for v,n in self.dom.items()):raise ValueError("domain extension")
        return State(D,self.groups)
