"""Positive integer relative-position kernel realization.
P columns are outgoing weighted edges source→destination.
K(q,k,d)=r_q P^d u_k; integer categorical moments and prior.
General SCC growth certificate; no fixed age mask.
"""
from dataclasses import dataclass
from collections import defaultdict
from math import comb
from fractions import Fraction as F
import pretrain_native_fresh_lexical_20261231 as L

def vec(v,n):
    D=defaultdict(int)
    for j,w in v:
        if type(j) is not int or not 0<=j<n or type(w) is not int or w<0:raise ValueError('nonnegative integer vector')
        if w:D[j]+=w
    return tuple(sorted(D.items()))
@dataclass(frozen=True)
class Model:
    P:tuple
    U:tuple
    R:tuple
    prior:tuple
    def __post_init__(self):
        n=len(self.P)
        P=tuple(vec(c,n) for c in self.P);U=tuple(vec(c,n) for c in self.U);R=tuple(vec(c,n) for c in self.R)
        prior=tuple(tuple(c) for c in self.prior)
        if not U or not R or len(prior)!=len(R) or not prior[0] or any(len(c)!=len(prior[0]) or any(type(x) is not int or x<=0 for x in c) for c in prior):raise ValueError('proper positive class prior')
        object.__setattr__(self,'P',P);object.__setattr__(self,'U',U);object.__setattr__(self,'R',R);object.__setattr__(self,'prior',prior)
        object.__setattr__(self,'n',n);object.__setattr__(self,'K',len(U));object.__setattr__(self,'Q',len(R));object.__setattr__(self,'A',len(prior[0]))
    def check_event(self,key,y):
        if key is None:
            if y is not None:raise ValueError('empty time step')
        elif type(key) is not int or not 0<=key<self.K or type(y) is not int or not 0<=y<self.A:raise ValueError('key/value')
    def check_query(self,q):
        if type(q) is not int or not 0<=q<self.Q:raise ValueError('query')

def reachable(P,root):
    X=set(root);Q=list(X)
    while Q:
        i=Q.pop()
        for j,w in P[i]:
            if j not in X:X.add(j);Q.append(j)
    return X

def trim(M):
    I=reachable(M.P,{i for u in M.U for i,w in u});rev=[[] for _ in M.P]
    for i,C in enumerate(M.P):
        for j,w in C:rev[j].append((i,w))
    O=reachable(rev,{i for r in M.R for i,w in r});S=tuple(sorted(I&O));ix={i:j for j,i in enumerate(S)}
    cv=lambda r:tuple((ix[i],w) for i,w in r if i in ix)
    return Model(tuple(cv(M.P[i]) for i in S),tuple(cv(u) for u in M.U),tuple(cv(r) for r in M.R),M.prior),S

def align(models):
    M=tuple(models)
    if not M or any((m.K,m.Q,m.A)!=(M[0].K,M[0].Q,M[0].A) for m in M):raise ValueError('same declared input/read/value domains')
    n=max(m.n for m in M)
    return tuple(m if m.n==n else Model(m.P+((),)*(n-m.n),m.U,m.R,m.prior) for m in M)

def common_quotient(models,types=None):
    """Positive integer aggregation preserving all declared models'
    unnormalized kernels simultaneously. Columns in same class have
    equal weighted totals into each destination class for each P,
    and equal read weights for each query/model. New state birth via
    atlas padding. Sufficient weighted partition, not all linear bases.
    """
    M=align(models);n=M[0].n;T=(None,)*n if types is None else tuple(types)
    if len(T)!=n:raise ValueError('state types')
    by=[]
    for m in M:
        a=[[] for _ in range(n)]
        for q,r in enumerate(m.R):
            for i,w in r:a[i].append((q,w))
        by.append(tuple(map(tuple,a)))
    def ids(keys):
        D={};R=[]
        for k in keys:
            D.setdefault(k,len(D));R.append(D[k])
        return tuple(R)
    P=ids((T[i],tuple(a[i] for a in by)) for i in range(n));rounds=checks=0
    while n:
        S=[]
        for i in range(n):
            z=[]
            for m in M:
                D=defaultdict(int)
                for j,w in m.P[i]:D[P[j]]+=w;checks+=1
                z.append(tuple(sorted(D.items())))
            S.append((P[i],tuple(z)))
        Q=ids(S);rounds+=1
        if len(set(Q))==len(set(P)):P=Q;break
        P=Q
    k=len(set(P));members=[[] for _ in range(k)]
    for i,g in enumerate(P):members[g].append(i)
    out=[]
    def agg(v):
        D=defaultdict(int)
        for i,w in v:D[P[i]]+=w
        return tuple(sorted(D.items()))
    for m in M:
        cols=tuple(agg(m.P[V[0]]) for V in members)
        read=tuple(tuple((g,dict(r).get(V[0],0)) for g,V in enumerate(members) if dict(r).get(V[0],0)) for r in m.R)
        out.append(Model(cols,tuple(agg(u) for u in m.U),read,m.prior))
    return tuple(out),dict(before=n,after=k,partition=P,rounds=rounds,weighted_edge_checks=checks)

def add_poly(a,b,w=1):
    z=list(a)+(max(0,len(b)-len(a)))*[0]
    for i,x in enumerate(b):z[i]+=w*x
    while z and z[-1]==0:z.pop()
    return tuple(z)
class Growth:
    """Exact classification of positive integer graph growth (on TRIMMED
    source/read domain). Unit cycles + condensation DAG iff polynomial
    observable walk coefficients. Per-component positive binomial envelope.
    """
    def __init__(self,M):
        self.M=M;P=M.P;self.groups=L.sccs(tuple(dict(r) for r in P));gmap={i:g for g,C in enumerate(self.groups) for i in C}
        self.where=gmap;self.cyclic=[];self.unit=[];self.cycle_order=[]
        for g,C in enumerate(self.groups):
            cyclic=len(C)>1 or any(j==i for i in C for j,w in P[i])
            rr=[tuple((j,w) for j,w in P[i] if gmap[j]==g) for i in C]
            unit=cyclic and all(len(r)==1 and r[0][1]==1 for r in rr)
            self.cyclic.append(cyclic);self.unit.append(unit)
            if unit:
                a=min(C);V=[a];i=a
                while True:
                    j=next(j for j,w in P[i] if gmap[j]==g)
                    if j==a:break
                    V.append(j);i=j
                if set(V)!=set(C):raise ArithmeticError('unit SCC')
                self.cycle_order.append(tuple(V))
            else:self.cycle_order.append(tuple(sorted(C)))
        self.bad=tuple(g for g,c in enumerate(self.cyclic) if c and not self.unit[g]);self.polynomial=not self.bad
        inc=[defaultdict(int) for _ in self.groups]
        for i,C in enumerate(P):
            v=gmap[i];tmp=defaultdict(int)
            for j,w in C:
                g=gmap[j]
                if g!=v:
                    if not v<g:raise ArithmeticError('SCC topological order')
                    tmp[g]+=w
            for g,w in tmp.items():inc[g][v]=max(inc[g][v],w)
        self.cross=tuple(dict(d) for d in inc)
        q=[0]*len(self.groups)
        for u in M.U:
            z=defaultdict(int)
            for i,w in u:z[gmap[i]]+=w
            for g,x in z.items():q[g]=max(q[g],x)
        self.inject=tuple(q);self.height=[];self.poly=[]
        for g,C in enumerate(self.groups):
            h=int(self.cyclic[g])+max((self.height[j] for j in inc[g]),default=0);self.height.append(h)
            if self.polynomial:
                p=(q[g],) if q[g] else ()
                for j,w in inc[g].items():p=add_poly(p,self.poly[j],w)
                if self.cyclic[g]:p=(0,)+p if p else ()
                self.poly.append(p)
        self.max_col=max((sum(w for j,w in r) for r in P),default=0);self.qmax=max((sum(w for i,w in u) for u in M.U),default=0)
    def bounds(self,T):
        if type(T) is not int or T<0:raise ValueError('declared time horizon')
        if not self.polynomial:return None
        return tuple(sum(a*comb(T,j) for j,a in enumerate(p) if j<=T) for p in self.poly)
    def widths(self,T):
        if type(T) is not int or T<0:raise ValueError('time horizon')
        if self.polynomial:return tuple(max(1,x.bit_length()) for x in self.bounds(T))
        W=self.max_col;q=self.qmax
        # Uniform finite-horizon fallback without constructing huge W**T.
        if not q or not T:b=1
        elif not W:b=max(1,q.bit_length())
        elif W==1:b=max(1,(q*T).bit_length())
        else:b=q.bit_length()+T*(W-1).bit_length()
        return (b,)*len(self.groups)
    def report(self,T):
        w=self.widths(T);return dict(polynomial=self.polynomial,branching_cycles=self.bad,height=max(self.height,default=0),
                    components=len(self.groups),unit_cycles=sum(self.unit),cycle_lengths=tuple(len(V) for V,z in zip(self.cycle_order,self.unit) if z),
                    binomial_coefficients=tuple(self.poly) if self.polynomial else None,bounds=self.bounds(T),widths=w,
                    packed_payload_bits=sum(len(C)*b*self.M.A for C,b in zip(self.groups,w)),max_col=self.max_col,max_inject=self.qmax)

# Exact parameter wire, physical code chooses sparse or bit-packed dense
# from actual entries. Input domains enumerated external IDs, no hidden key
# encoder or tokenization price included.
def uint(n):
    if type(n) is not int or n<0:raise ValueError('uint')
    q=bytearray()
    while n>=128:q.append((n&127)|128);n>>=7
    q.append(n);return bytes(q)
class Reader:
    def __init__(self,w):self.w=w;self.i=0
    def get(self,n):
        x=self.w[self.i:self.i+n]
        if len(x)!=n:raise ValueError('truncated wire')
        self.i+=n;return x
    def u(self):
        v=s=0
        while True:
            b=self.get(1)[0];v|=(b&127)<<s
            if b<128:return v
            s+=7
def pack_table(rows,n):
    out=bytearray(b'\x00')
    for r in rows:
        out+=uint(len(r))
        for j,w in r:out+=uint(j)+uint(w)
    b=max((w.bit_length() for r in rows for j,w in r),default=0)
    size=(len(rows)*n*b+7)//8
    head=b'\x01'+uint(b)
    if len(head)+size>=len(out):return bytes(out)
    if not b:return head
    D=bytearray(size);off=0
    for r in rows:
        v=dict(r)
        for i in range(n):
            x=v.get(i,0);j,k=divmod(off,8);nb=(k+b+7)//8
            if x:D[j:j+nb]=((int.from_bytes(D[j:j+nb],'little')|(x<<k))).to_bytes(nb,'little')
            off+=b
    return head+bytes(D)
def read_table(r,N,n):
    t=r.get(1)[0];out=[]
    if t==0:
        for _ in range(N):
            a=tuple((r.u(),r.u()) for _ in range(r.u()))
            if vec(a,n)!=a:raise ValueError('noncanonical sparse table')
            out.append(a)
    elif t==1:
        b=r.u();q=r.get((N*n*b+7)//8);off=0
        if not b:return ((),)*N
        for _ in range(N):
            A=[]
            for i in range(n):
                j,k=divmod(off,8);nb=(k+b+7)//8;x=(int.from_bytes(q[j:j+nb],'little')>>k)&((1<<b)-1)
                if x:A.append((i,x))
                off+=b
            out.append(tuple(A))
        if q and off%8 and q[-1]>>(off%8):raise ValueError('padding bits')
    else:raise ValueError('table mode')
    return tuple(out)
def pack(M):
    prior=tuple(tuple((i,x) for i,x in enumerate(v)) for v in M.prior)
    return b'RPA1'+b''.join(uint(x) for x in (M.n,M.K,M.Q,M.A))+pack_table(M.P,M.n)+pack_table(M.U,M.n)+pack_table(M.R,M.n)+pack_table(prior,M.A)
def unpack(w):
    r=Reader(w)
    if r.get(4)!=b'RPA1':raise ValueError('relative operator wire')
    n,K,Q,A=(r.u() for _ in range(4));P=read_table(r,n,n);U=read_table(r,K,n);R=read_table(r,Q,n)
    V=read_table(r,Q,A)
    if any(len(v)!=A for v in V) or r.i!=len(w):raise ValueError('prior/wire')
    M=Model(P,U,R,tuple(tuple(x for i,x in r0) for r0 in V))
    if pack(M)!=w:raise ValueError('noncanonical model wire')
    return M

def scalar_step(P,x):
    z=defaultdict(int)
    for i,a in x.items():
        if a:
            for j,w in P[i]:z[j]+=a*w
    return dict(z)
def kernel(M,q,k,d):
    if type(d) is not int or d<0:raise ValueError('lag')
    M.check_query(q)
    if type(k) is not int or not 0<=k<M.K:raise ValueError('key')
    z=dict(M.U[k])
    for _ in range(d):
        z=scalar_step(M.P,z)
        if not z:break
    return sum(w*z.get(i,0) for i,w in M.R[q])

def explicit_counts(M,history,q):
    """Strong exact direct age kernel reference, backward adjoint on
    each lag, no use of recurrent moment representation."""
    M.check_query(q);out=list(M.prior[q]);r=dict(M.R[q]);ops=0
    for k,y in reversed(history):
        if k is not None:
            M.check_event(k,y);out[y]+=sum(w*r.get(i,0) for i,w in M.U[k]);ops+=2*len(M.U[k])+1
        z={}
        for i,C in enumerate(M.P):
            v=sum(w*r.get(j,0) for j,w in C);ops+=2*len(C)
            if v:z[i]=v
        r=z
    return tuple(out),ops

def distance(P,starts,targets):
    S=set(starts);Q=list(sorted(S));d={i:0 for i in Q};p=0
    while p<len(Q):
        i=Q[p];p+=1
        if i in targets:return d[i]
        for j,w in P[i]:
            if j not in d:d[j]=d[i]+1;Q.append(j)
    return None

def exponential_witness(M):
    """Structural constants certifying an observable exponential kernel
    and bounded record-max jumps. No sample fitting. Binary-value
    information lower requires >=2 allowed value classes."""
    M0,keep=trim(M);G=Growth(M0)
    if G.polynomial:return None
    g=G.bad[0];S=set(G.groups[g]);i=next(i for i in sorted(S) if sum(w for j,w in M0.P[i] if j in S)>=2)
    E=[]
    for j,w in M0.P[i]:
        if j in S:E.extend([j]*min(w,2))
        if len(E)>=2:break
    D=tuple(tuple((j,w) for j,w in R if j in S) if k in S else () for k,R in enumerate(M0.P))
    a,b=(1+distance(D,[j],{i}) for j in E[:2]);period=a+b
    k=next(k for k,u in enumerate(M0.U) if distance(M0.P,[j for j,w in u],{i}) is not None)
    q=next(q for q,r in enumerate(M0.R) if distance(M0.P,[i],{j for j,w in r}) is not None)
    offset=distance(M0.P,[j for j,w in M0.U[k]],{i})+distance(M0.P,[i],{j for j,w in M0.R[q]})
    pair,_=trim(Model(M0.P,(M0.U[k],),(M0.R[q],),(M0.prior[q],)));n=pair.n
    x={i:1 for i in range(n)}
    for _ in range(n):x=scalar_step(pair.P,x)
    jump=sum(w*x.get(j,0) for j,w in pair.R[0]);assert jump>=1
    first=max(kernel(pair,0,0,d) for d in range(n));assert first>0
    return dict(query=q,key=k,branching_state=keep[i],pair_trim_states=n,closed_walk_lengths=(a,b),
                progression_offset=offset,progression_period=period,record_jump_bound=jump,initial_record=first,
                binary_values_admitted=M.A>=2)
