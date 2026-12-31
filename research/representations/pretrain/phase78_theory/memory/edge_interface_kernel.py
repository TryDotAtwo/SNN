"""General exact numeric parent-slot / child-root relation compiler.
Positive factor messages, extra root scalar, actual portable wire.
No raw source acquisition or relation fitting in this module."""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter
from math import gcd,lcm
from itertools import product
from latent_capture_factor import cap,uv,pq,Refused
from latent_symbolic_factor import Decode
from typed_interface_bank import Nat
from typed_interface_forest import TypedInside
def q(x):
    if not isinstance(x,(int,F))or x<0:raise ValueError("nonnegative exact coefficient")
    return F(x)
def qrow(V):
    V=tuple(map(q,V));L=tuple((j,p)for j,p in enumerate(V)if p)
    P=tuple(sorted(set(V)));n=(len(P)-1).bit_length()if P else 0
    B=[b'\0'+b''.join(map(pq,V)),b'\1'+uv(len(L))+b''.join(uv(j)+pq(p)for j,p in L)]
    if P:
        ix={p:j for j,p in enumerate(P)};z=0
        for p in reversed(V):z=(z<<n)|ix[p]
        B.append(b'\3'+uv(len(P))+b''.join(map(pq,P))+z.to_bytes((n*len(V)+7)//8,'little'))
        # Default exceptions with actual coefficient and index prices.
        # Choose minimum analytically before constructing one row.
        C=Counter(V);freq=Counter();total=sum(len(uv(j))+len(pq(p))for j,p in enumerate(V))
        for j,p in enumerate(V):freq[p]+=len(uv(j))+len(pq(p))
        p0=min(P,key=lambda p:(1+len(pq(p))+len(uv(len(V)-C[p]))+total-freq[p],p))
        E=tuple((j,v)for j,v in enumerate(V)if v!=p0)
        B.append(b'\2'+pq(p0)+uv(len(E))+b''.join(uv(j)+pq(v)for j,v in E))
    return min(B,key=lambda w:(len(w),w))
def readqrow(D,n):
    k=D.byte()
    if k==0:return tuple(D.q()for _ in range(n))
    if k in (1,2):
        p=F(0)if k==1 else D.q();R=[p]*n;j=-1
        for _ in range(D.count()):
            i,v=D.u(),D.q()
            if not j<i<n or v==p:raise ValueError("row exception")
            R[i]=v;j=i
        return tuple(R)
    if k==3:
        P=tuple(D.q()for _ in range(D.count()))
        if not P or P!=tuple(sorted(set(P))):raise ValueError("type palette")
        a=(len(P)-1).bit_length();z=0
        for j in range((n*a+7)//8):z|=D.byte()<<(8*j)
        if z>>(n*a):raise ValueError("row padding")
        return tuple(P[(z>>(i*a))&((1<<a)-1)]for i in range(n))
    raise ValueError("relation row")
def matrixwire(R):
    L=tuple(qrow(v)for v in R);P=tuple(sorted(set(L)));ix={v:i for i,v in enumerate(P)}
    a=b'\0'+b''.join(L);b=b'\1'+uv(len(P))+b''.join(uv(len(v))+v for v in P)+b''.join(uv(ix[v])for v in L)
    return min((a,b),key=lambda w:(len(w),w))
def readmatrix(D,n,k):
    j=D.byte()
    if j==0:return tuple(readqrow(D,k)for _ in range(n))
    if j!=1:raise ValueError("matrix encoding")
    P=[]
    for _ in range(D.count()):
        w=D.field();d=Decode(w);R=readqrow(d,k)
        if d.i!=len(w)or qrow(R)!=w:raise ValueError("matrix row wire")
        P.append(R)
    return tuple(P[D.u()]for _ in range(n))
def slot_order(arity):return tuple((r,i)for r,m in enumerate(arity)for i in range(m))
def relation_from_guard(G):
    # GuardedModel actual source ABI: absent rows/pairs default allowed.
    M=G.M;n=len(M.weights);S=slot_order(tuple(r.arity for r in M.grammar.decoded))
    return tuple(tuple(F(j not in G.forbidden.get(s,()))for j in range(n))for s in S)
def check_relation(R,n):
    R=tuple(tuple(map(q,v))for v in R)
    if any(len(v)!=n for v in R):raise ValueError("relation shape")
    return R
def transpose(M,n):return tuple(tuple(row[i]for row in M)for i in range(n))
def primitive(v):
    d=lcm(*(x.denominator for x in v));V=tuple(x.numerator*(d//x.denominator)for x in v);g=gcd(*V)
    return (tuple(F(x//g)for x in V),F(g,d))if g else (V,F(0))
def rays(cols,primitive_integer,max_factor_entries=None):
    """Each nonzero column ray is a reusable type. Allzero columns
    carry no child message but remain possible roots."""
    V=[];at={};B=[]
    for v in cols:
        z=sum(v)
        if not z:B.append((None,F(0)));continue
        u=tuple(x/z for x in v);j=at.get(u)
        if j is None:
            j=len(V);at[u]=j;V.append(primitive(v)[0]if primitive_integer else v)
        p=next(i for i,x in enumerate(v)if x);B.append((j,v[p]/V[j][p]))
    K=len(V)
    if max_factor_entries is not None and K*(len(B)+(len(cols[0])if cols else 0))>max_factor_entries:raise Refused('factor coefficient entry cap')
    A=transpose(V,len(cols[0]))if cols else ()
    B=tuple(tuple(p if j==a else F(0)for a in range(K))for j,p in B)
    return A,B
@dataclass(frozen=True)
class Factorization:
    A:tuple # slot x type
    B:tuple # rule x type (transposed conventional B)
    k:int
    name:str
    def __post_init__(self):
        A=tuple(tuple(map(q,r))for r in self.A);B=tuple(tuple(map(q,r))for r in self.B)
        if type(self.k)!=int or self.k<0 or any(len(v)!=self.k for v in A+B):raise ValueError("factor shape")
        object.__setattr__(self,'A',A);object.__setattr__(self,'B',B)
    def check(self,G):
        if len(G)!=len(self.A)or any(len(v)!=len(self.B)for v in G):raise ValueError("relation dimensions")
        # Verify the NUMERIC kernel at every cell; same support not enough.
        for i,r in enumerate(G):
            for j,x in enumerate(r):
                if sum(a*b for a,b in zip(self.A[i],self.B[j]))!=x:raise ValueError("factor is not exact numeric relation")
        return self
    def price(self):return uv(self.k)+matrixwire(self.A)+matrixwire(self.B)
    def work(self,arity):
        if len(self.B)!=len(arity)or len(self.A)!=sum(arity):raise ValueError("rule shape")
        # Per rule fold named worst mul over all type payloads, excluding
        # root scalar add across edges and numeric limb/scratch costs.
        C=[];D=[];j=0
        for r,m in enumerate(arity):
            C.append(sum(sum(x!=0 and x!=1 for x in v)+1 for v in self.A[j:j+m])+sum(x!=0 and x!=1 for x in self.B[r]));D.append(sum(max(0,sum(bool(x)for x in v)-1)for v in self.A[j:j+m]));j+=m
        return dict(message_lanes=self.k+1,factor_entries=sum(sum(bool(x)for x in v)for v in self.A+self.B),rule_mul_upper=tuple(C),rule_add_upper=tuple(D))
def direct_factor(G,n):
    return Factorization(G,tuple(tuple(F(i==j)for i in range(n))for j in range(n)),n,"root_rule_identity")
def column_factor(G,n,primitive_integer=True,max_factor_entries=None):
    if not G:return Factorization((),((),)*n,0,"empty_slot_relation")
    A,B=rays(transpose(G,n),primitive_integer,max_factor_entries)
    return Factorization(A,B,len(B[0]),"column_ray_primitive"if primitive_integer else"column_ray_observed")
def row_factor(G,n,primitive_integer=True,max_factor_entries=None):
    if not G:return Factorization((),((),)*n,0,"empty_slot_relation")
    B,A=rays(G,primitive_integer,max_factor_entries)
    return Factorization(A,B,len(A[0]),"row_ray_primitive"if primitive_integer else"row_ray_observed")
def hull_factor(G,n,max_records,max_pivots,primitive_integer=True,max_factor_entries=None):
    """Exact restricted nonnegative generator menu using actual
    normalized column rays. Not global minimum nonnegative rank."""
    from pretrain_native_convex_lp_20261231 import PhaseOne
    C=transpose(G,n);V=[];idx={};Z=[]
    for c in C:
        p=sum(c)
        if not p:Z.append((None,p));continue
        u=tuple(x/p for x in c);j=idx.get(u)
        if j is None:j=len(V);idx[u]=j;V.append(u)
        Z.append((j,p))
    active=set(range(len(V)));deleted={};pivots=ops=peak=calls=skips=0
    for j in range(len(V)):
        D=tuple(sorted(active-{j}))
        if not D:continue
        cap0=None if max_pivots is None else max(0,max_pivots-pivots)
        lp=PhaseOne(transpose(tuple(V[i]for i in D),len(G)),V[j],max_records=max_records,max_pivots=cap0)
        calls+=1;pivots+=lp.pivots;ops+=lp.scalar_ops;peak=max(peak,lp.records if lp.reason!='tableau record cap' else 0)
        if lp.feasible is None:skips+=1;continue
        if lp.feasible:
            deleted[j]={D[i]:v for i,v in lp.solution.items()};active.remove(j)
    R=tuple(sorted(active));at={j:i for i,j in enumerate(R)};k=len(R)
    if max_factor_entries is not None and k*(len(G)+n)>max_factor_entries:return None,dict(lp_calls=calls,lp_pivots=pivots,lp_ops=ops,lp_peak_tableau_records=peak,lp_refused=skips,restricted_extreme_certificate=not skips,reason='factor coefficient entry cap after LP')
    F0={j:tuple(F(i==j)for i in R)for j in R}
    for j,m in reversed(tuple(deleted.items())):
        F0[j]=tuple(sum(w*F0[u][i]for u,w in m.items())for i in range(k))
    A0=tuple(V[j]for j in R);scale=tuple(F(1)for _ in R)
    if primitive_integer:
        T=tuple(primitive(v)for v in A0);A0=tuple(v for v,p in T);scale=tuple(p for v,p in T)
    A=transpose(A0,len(G));B=tuple(tuple(F(0)if j is None else p*F0[j][i]*scale[i]for i in range(k))for j,p in Z)
    net=Factorization(A,B,k,"column_hull_primitive"if primitive_integer else"column_hull_probability")
    return net.check(G),dict(lp_calls=calls,lp_pivots=pivots,lp_ops=ops,lp_peak_tableau_records=peak,lp_refused=skips,restricted_extreme_certificate=not skips)
class EdgeBank:
    """Same typed inside ABI as prior TYP1, actual arbitrary positive
    factor kernel and extra scalar root-read channel."""
    def __init__(self,arity,k,A,B,weights,S=Nat,max_mul=None,max_cache=None,known_messages=False,identity=False):
        from typed_interface_bank import Shape
        self.shape=Shape(k+1,1,tuple(arity));self.k=k;self.S=S;self.W=tuple(weights)
        self.A=tuple(tuple(v)for v in A);self.identity=bool(identity);self.B=()if identity else tuple(tuple(v)for v in B)
        if len(self.A)!=sum(arity)or (k!=len(arity)if identity else len(self.B)!=len(arity))or any(len(v)!=k for v in self.A+self.B)or len(weights)!=len(arity):raise ValueError("edge kernel shape")
        self.off=[];j=0
        for m in arity:self.off.append(j);j+=m
        self.sparse=tuple(tuple((i,p)for i,p in enumerate(v)if p!=S.zero)for v in self.A)
        self.default={};self.default_reads=0
        if S is Nat and known_messages:
            scales={1}if self.identity else set(sum(v)for v in self.B)
            # All numeric child messages have sum=scale*root mass.
            # Only numeric route may use signed corrections; symbolic
            # path remains positive under all support-changing edits.
            if len(scales)==1 and next(iter(scales))>0:
                h=next(iter(scales))
                for i,R in enumerate(self.A):
                    freq=Counter(R)
                    if not freq:continue
                    p=min(freq,key=lambda z:(len(R)-freq[z]+bool(z),z))
                    D=tuple((j,q-p)for j,q in enumerate(R)if q!=p)
                    if p and len(D)+1<len(self.sparse[i]):self.default[i]=(p*h,D)
        self.muls=self.adds=self.folds=self.hits=0;self.memo={};self.mcap=cap(max_mul);self.ccap=cap(max_cache)
    def mul(self,a,b):
        if a==self.S.zero or b==self.S.zero:return self.S.zero
        if a==self.S.one:return b
        if b==self.S.one:return a
        if self.mcap is not None and self.muls>=self.mcap:raise Refused("edge fold scalar multiply cap")
        self.muls+=1;return self.S.mul(a,b)
    def sum(self,V):
        V=tuple(V);self.adds+=max(0,len(V)-1);return self.S.sum(V)
    def scalar(self,r,C):
        z=self.W[r]
        for i,v in enumerate(C):
            a=self.off[r]+i;R=self.sparse[a];d=self.default.get(a)
            V=tuple((j,w)for j,w in R if v[j]!=self.S.zero)
            if d is not None:
                p,D=d;U=tuple((j,w)for j,w in D if v[j])
                direct_m=sum(w!=1 and v[j]!=1 for j,w in V);dm=int(bool(v[-1])and p!=1 and v[-1]!=1)+sum(abs(w)!=1 and v[j]!=1 for j,w in U)
                if len(U)+bool(v[-1])<len(V) and dm<=direct_m:
                    val=self.mul(p,v[-1]);self.default_reads+=1
                    for j,w in U:
                        a0=self.mul(abs(w),v[j]);val=val+a0 if w>0 else val-a0;self.adds+=1
                    if val<0:raise RuntimeError("positive numeric relation read")
                else:val=self.sum(self.mul(w,v[j])for j,w in V)
            else:val=self.sum(self.mul(w,v[j])for j,w in V)
            z=self.mul(z,val)
            if z==self.S.zero:break
        return z
    def fold(self,r,C):
        C=tuple(tuple(v)for v in C)
        if len(C)!=self.shape.arity[r]or any(len(v)!=self.k+1 for v in C):raise ValueError("edge rule arity")
        key=r,C
        if key in self.memo:self.hits+=1;return self.memo[key]
        z=self.scalar(r,C);v=(tuple(z if j==r else self.S.zero for j in range(self.k))if self.identity else tuple(self.mul(w,z)for w in self.B[r]))+(z,);self.folds+=1
        if self.ccap is None or len(self.memo)<self.ccap:self.memo[key]=v
        return v
    def root(self,V):return V[-1]
    def type_weight(self,r,t):return (self.S.one if r==t else self.S.zero)if self.identity else self.B[r][t]
    def report(self):return dict(message_lanes=self.k+1,default_read_calls=self.default_reads,fold_calls=self.folds,fold_cache_hits=self.hits,fold_cache_records=len(self.memo),scalar_mul=self.muls,scalar_add_proxy=self.adds)
