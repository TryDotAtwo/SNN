"""Exact lifted exchangeability posterior for the actual symmetric JBM1.

A second execution representation, not a new generative model. Public
keys in each block have the same actual bucket and complete past
likelihood incidence. Each state is an occupancy histogram per block
and collapsed sufficient statistics for shared bucket/answer rows.
Joint weights preserve all uncertainty. Class columns are gauge
canonical. Splits use exact hypergeometric conditional probabilities.
No raw loader, source fixture, assumed learned class IDs, or future
last-use. General density-DAG migration is possible without raw replay.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
from bayesian_marked_forest import (ONE,ZERO,Component,Refused,guard,pair,
                                    add,mul,div,pbytes,u,rational,Read)
from bayesian_map_head import State as General

def _ib(L,n):
    if type(n)is not int or n<0:raise ValueError("nonnegative actual count")
    if L.bits is not None and n.bit_length()>L.bits:raise Refused("exchangeable integer width")
    return n
def _iv(L,a,b):
    L.charge();return _ib(L,a*b)
def _choose(L,n,k):
    if not 0<=k<=n:return 0
    k=min(k,n-k);x=1
    for j in range(1,k+1):
        L.charge();x=_ib(L,x*(n-k+j)//j)
    return x
def _multi(L,h):
    r=sum(h);x=1
    for j in h:x=_iv(L,x,_choose(L,r,j));r-=j
    return x
def _prod(L,v):
    x=1
    for y in v:x=_iv(L,x,y)
    return x
def _scalar(x,L):
    x=F(x);guard(L,x);return x,x
def _rising(x,n,L):
    z=F(1)
    for j in range(n):
        L.charge();z*=x+j;guard(L,z)
    return z

def histograms(n,caps,L):
    """Actual bounded weak compositions; lexical iterative generator."""
    caps=tuple(caps);k=len(caps)
    if k<1 or n<0 or min(caps)<0:raise ValueError("actual occupancy domain")
    z=5*k+3;L.take(z)
    try:
        tail=[0]*(k+1);r=[0]*k;x=[0]*k
        for j in range(k-1,-1,-1):tail[j]=_ib(L,tail[j+1]+caps[j])
        if n>tail[0]:return
        i=0;r[0]=n;x[0]=max(0,n-tail[1])
        while i>=0:
            L.charge()
            if x[i]>min(caps[i],r[i]):
                i-=1
                if i>=0:x[i]+=1
            elif i==k-1:
                if x[i]==r[i]:yield tuple(x)
                x[i]+=1
            else:
                r[i+1]=r[i]-x[i];i+=1;x[i]=max(0,r[i]-tail[i+1])
    finally:L.release(z)

def _split_weights(h,m,L):
    N=sum(h)
    if not 0<=m<=N:raise ValueError("actual child block size")
    d=_choose(L,N,m)
    for a in histograms(m,h,L):
        p=F(_prod(L,(_choose(L,n,i)for n,i in zip(h,a))),d);guard(L,p)
        if p:yield a,p

def _birth_weights(m,K,prior,L):
    """Uniform independent or shared symmetric KT conditional urn."""
    if prior is not None and len(prior)!=K:raise ValueError("actual bucket count width")
    if prior is None:
        # Avoid unchecked enormous exponentiation.
        den=1
        for _ in range(m):den=_iv(L,den,K)
    else:den=_rising(F(K,2)+sum(prior),m,L)
    for h in histograms(m,(m,)*K,L):
        x=F(_multi(L,h),den) if prior is None else F(_multi(L,h))/den
        if prior is not None:
            for c,n in zip(prior,h):x*=_rising(F(1,2)+c,n,L);guard(L,x)
        guard(L,x)
        if x:yield h,x

def _canon(C):return tuple(sorted(C))
def _cost(C,w):
    return 4+sum(2+sum(1+(n.bit_length()+7)//8 for n in c)for c in C)+pbytes(w)
class Table:
    """Named occupied cells/limbs; allocator and hard AS separate."""
    def __init__(self,L):self.L=L;self.D={};self.held=0
    def put(self,C,w):
        if w[1]==0:return
        L=self.L;L.charge(len(C)+sum(map(len,C)));C=_canon(C);a=self.D.get(C)
        if a is not None:w=add(a,w,L)
        n=_cost(C,w);old=0 if a is None else _cost(C,a);d=n-old
        if d>0:L.take(d)
        try:self.D[C]=w
        except BaseException:
            if d>0:L.release(d)
            raise
        if d<0:L.release(-d)
        self.held+=d
    def close(self):self.L.release(self.held);self.held=0;self.D.clear()
    def total(self):
        z=ZERO
        for w in self.D.values():self.L.charge();z=add(z,w,self.L)
        return z
    def scale(self,x):
        if x<=0:raise ValueError("actual positive common gauge")
        # Rebuild in separate table; old exact table remains on refusal.
        R=Table(self.L)
        try:
            for c,w in self.D.items():R.put(c,div(w,(x,x),self.L))
            return R
        except BaseException:R.close();raise

@dataclass(frozen=True)
class Block:
    bucket:object # None or actual immutable bucket bytes
    keys:tuple    # actual (group,rawbytes) sorted unique keys
    def __post_init__(self):
        if not self.keys or tuple(sorted(set(self.keys)))!=self.keys or self.bucket is not None and type(self.bucket)is not bytes:raise ValueError("actual exchangeability block")

def profiles(f,L):
    """Complete role N/H vector, including every physical alias once.
    The owner's raw-feature count chart already preserves binding multiplicity.
    """
    k=f.k;m=len(f.roles);D={}
    if type(k)is not int or k<1 or m<2:raise ValueError("actual variable arity/inverse chart")
    for j,R in enumerate(f.roles):
        for c,v in R.items():
            if type(c)is not tuple or len(c)!=2 or type(c[0])is not int or c[0]<0 or type(c[1])is not bytes:raise ValueError("actual typed physical key")
            v=tuple(v);L.charge(k)
            if len(v)!=k or any(type(i)is not int or i<0 for i in v)or not v[0]or any(i>v[0]for i in v[1:]):raise ValueError("actual complete donor/inverse counts")
            if c not in D:D[c]=[0]*(m*k)
            for i,x in enumerate(v):D[c][j*k+i]=_ib(L,D[c][j*k+i]+x)
    return {c:tuple(v)for c,v in D.items()}

def _geometry_cost(B,buckets):
    return 4+sum(4+sum(3+len(w)for g,w in a.keys)+(0 if a.bucket is None else len(a.bucket))for a in B)+sum(2+len(w)for w in buckets)
def _split(T,i,m,k):
    Q=Table(T.L);L=T.L
    try:
        for C,w in T.D.items():
            h=tuple(c[i]for c in C)
            for a,p in _split_weights(h,m,L):
                x=tuple(c[:i]+(v,c[i]-v)+c[i+1:]for c,v in zip(C,a))
                Q.put(x,mul(w,(p,p),L))
        return Q
    except BaseException:Q.close();raise
def _insert_bucket(T,i):
    Q=Table(T.L)
    try:
        for C,w in T.D.items():Q.put(tuple(c[:i]+(0,)+c[i:]for c in C),w)
        return Q
    except BaseException:Q.close();raise
def _birth(T,i,at_bucket,m,K):
    Q=Table(T.L);L=T.L
    try:
        for C,w in T.D.items():
            h0=None if at_bucket is None else tuple(c[at_bucket]for c in C)
            for h,p in _birth_weights(m,K,h0,L):
                R=[]
                for c,v in zip(C,h):
                    if at_bucket is not None:c=c[:at_bucket]+(_ib(L,c[at_bucket]+v),)+c[at_bucket+1:]
                    R.append(c[:i]+(v,)+c[i:])
                Q.put(tuple(R),mul(w,(p,p),L))
        return Q
    except BaseException:Q.close();raise

def _hits(C,P,k,m,L):
    """Exact label-specific n,h from occupied exchangeability blocks."""
    N=[];H=[]
    for col in C:
        r=[0]*(m*k)
        for i,p in enumerate(P):
            n=col[i]
            if n:
                for j,v in enumerate(p):
                    if v:r[j]=_ib(L,r[j]+_iv(L,n,v))
        n=_prod(L,(r[j*k]for j in range(m)))
        h=0
        for a in range(1,k):h=_ib(L,h+_prod(L,(r[j*k+a]for j in range(m))))
        if h>n:raise ValueError("actual disjoint complete inverse certificate violated")
        N.append(n);H.append(h)
    return _ib(L,sum(N)),tuple(H)

@dataclass
class Cut:
    owner:object
    epoch:int
    blocks:tuple
    buckets:tuple
    table:object
    owned:bool
    profiles:tuple
    k:int
    m:int
    old:tuple
    current:tuple
    held:int
    closed:bool=False
    def close(self):
        if not self.closed:
            if self.owned:self.table.close()
            self.owner.L.release(self.held);self.held=0;self.closed=True
    def _check(self):
        if self.closed or self.epoch!=self.owner.epoch:raise ValueError("stale actual exchangeability cut")
    def factors(self,C):
        n,h=_hits(C,self.profiles,self.k,self.m,self.owner.L)
        a=self.owner.M.rate;L=self.owner.L
        o=_scalar(1-a,L)
        if not n:o=add(o,mul(_scalar(a,L),div(self.old,self.current,L),L),L)
        return o,tuple(div(_scalar(F(a*v,n),L),self.current,L)if n and v else ZERO for v in h)
    def components(self):
        """Q relative current query, and exact *conditional* old/literal
        answer component intervals after this observed query. No commit."""
        self._check();S=self.owner;L=S.L;H=S.H;Q=ZERO;A=[ZERO]*(H if H else 1)
        b=len(self.blocks)+len(self.buckets)
        for C,w in self.table.D.items():
            o,t=self.factors(C);z=o
            for v in t:z=add(z,v,L)
            Q=add(Q,mul(w,z,L),L)
            if not H:A[0]=Q;continue
            A[0]=add(A[0],mul(w,o,L),L)
            for c,v in zip(C,t):
                if not v[1]:continue
                h=c[b:];n=H+2*sum(h)
                for j,d in enumerate(h):
                    y=mul(mul(w,v,L),_scalar(F(1+2*d,n),L),L);A[j]=add(A[j],y,L)
        q=div(Q,S.mass,L)
        W=tuple((max(F(0),v[0]),min(F(1),v[1]))for v in (div(x,Q,L)for x in A))
        if sum(x[0]for x in W)>1 or sum(x[1]for x in W)<1 or any(x[0]>x[1]for x in W):raise ArithmeticError("actual proper answer component enclosure")
        return q,W
    def stage(self,target,By):
        """Positive full observed query+answer likelihood and posterior."""
        self._check();S=self.owner;M=S.M;L=S.L;H=S.H
        By=pair(By,L)
        if not 0<By[0]<=By[1]<=1 or target is not None and(type(target)is not int or not 0<=target<len(M.answers)):raise ValueError("actual known old stopped answer and opaque literal")
        Q=ZERO;T=Table(L);b=len(self.blocks)+len(self.buckets)
        def put(C,w):
            if M.local:C=tuple(c[len(self.blocks):]for c in C)
            T.put(C,w)
        try:
            for C,w in self.table.D.items():
                o,t=self.factors(C);z=o
                for v in t:z=add(z,v,L)
                Q=add(Q,mul(w,z,L),L)
                if not H:put(C,mul(w,z,L));continue
                put(C,mul(w,o,L))
                for i,(c,v) in enumerate(zip(C,t)):
                    if not v[1]:continue
                    h=c[b:];d=H+2*sum(h)
                    for j in (0,)if target is None else(0,target+1):
                        w0=mul(w,mul(v,_scalar(F(1+2*h[j],d),L),L),L)
                        if j:w0=div(w0,By,L)
                        a=b+j;y=c[:a]+(_ib(L,c[a]+1),)+c[a+1:]
                        put(C[:i]+(y,)+C[i+1:],w0)
            J=T.total()
            if Q[0]<=0 or J[0]<=0:raise Refused("actual positive joint evidence unresolved")
            R=T.scale(J[1]);T.close();T=R
            B=()if M.local else self.blocks
            mass=div(J,(J[1],J[1]),L);q=div(Q,S.mass,L)
            j=div(J,S.mass,L);a=div(J,Q,L)
            g=_geometry_cost(B,self.buckets);L.take(g)
            try:return Trial(S,self.epoch,B,self.buckets,T,mass,q,j,a,g)
            except BaseException:L.release(g);raise
        except BaseException:T.close();raise

@dataclass
class Trial:
    owner:object;epoch:int;blocks:tuple;buckets:tuple;table:object
    mass:tuple;query:tuple;joint:tuple;answer:tuple;geometry:int;closed:bool=False
    def close(self):
        if not self.closed:self.table.close();self.owner.L.release(self.geometry);self.closed=True

class State:
    """Same JBM1 physical priors, collapsed exact or directed posterior."""
    def __init__(self,M,L,reference):
        if type(reference)is not bytes or len(reference)!=32:raise ValueError("actual reference identity")
        self.M=M;self.L=L;self.reference=reference;self.H=len(M.answers)+1 if M.head else 0
        self.blocks=();self.buckets=();self.geometry=_geometry_cost((),());L.take(self.geometry)
        self.T=Table(L);self.mass=ONE;self.epoch=0;self.closed=False
        try:self.T.put(((0,)*self.H,)*M.K,ONE)
        except BaseException:self.close();raise
    def close(self):
        if not self.closed:self.T.close();self.L.release(self.geometry);self.closed=True
    def prepare(self,f,scope=None,*,owner_certified=False):
        """Refine only current actual prior chart. No future usage.
        The base table is untouched on every named refusal.
        """
        if self.closed or not owner_certified or self.M.local and type(scope)is not bytes:raise ValueError("actual full proper prior-chart/loop/reset certificate")
        L=self.L;M=self.M;k=f.k;m=len(f.roles)
        old=pair(f.old,L);cur=pair(f.current,L)
        if not 0<old[0]<=old[1]<=1 or not 0<cur[0]<=cur[1]<=1:raise ValueError("actual old/current stopped query masses")
        # Conservative named live profile/roster scalar and key-byte
        # records, not Python allocator or RSS.
        held=4*_geometry_cost(self.blocks,self.buckets)+sum((8+4*m*k)*len(r)+sum(len(c[1])for c in r)for r in f.roles)+4*m*k*len(self.blocks)
        L.take(held);T=self.T;owned=False
        def use(Q):
            nonlocal T,owned
            if owned:T.close()
            T=Q;owned=True
        try:
            P=profiles(f,L);Z=(0,)*(m*k);B=list(self.blocks);buckets=list(self.buckets);seen=set()
            if any(c[0]not in M.P.groups for c in P):raise ValueError("actual same raw feature group")
            i=0;A=[]
            # Metadata never coarsened solely because of a current tie;
            # old query evidence may distinguish the old groups.
            while i<len(B):
                a=B[i];G={}
                for c in a.keys:
                    L.charge();seen.add(c);G.setdefault(P.get(c,Z),[]).append(c)
                items=sorted(G.items())
                if len(items)>1:
                    # Repeated binary split; each conditional allocation
                    # uses actual remaining histogram and fixed subset size.
                    groups=[Block(a.bucket,tuple(v))for _,v in items]
                    for j,g in enumerate(groups[:-1]):use(_split(T,i+j,len(g.keys),M.K))
                    B[i:i+1]=groups
                A.extend(p for p,_ in items);i+=len(items)
            F0={}
            for c,p in P.items():
                if c not in seen:
                    b=M.bucket(c,L);F0.setdefault((b,p),[]).append(c)
            for (b,p),R in sorted(F0.items(),key=lambda x:(x[0][0]is not None,x[0][0]or b'',x[0][1])):
                if b is not None and b not in buckets:
                    use(_insert_bucket(T,len(B)+len(buckets)));buckets.append(b)
                a=Block(b,tuple(sorted(R)));j=None if b is None else len(B)+buckets.index(b)
                use(_birth(T,len(B),j,len(a.keys),M.K));B.append(a);A.append(p)
            # Additional actual retained schema and profile vectors.
            q=_geometry_cost(B,buckets)+len(A)*(m*k+2)
            L.take(q);held+=q
            return Cut(self,self.epoch,tuple(B),tuple(buckets),T,owned,tuple(A),k,m,old,cur,held)
        except BaseException:
            if owned:T.close()
            L.release(held);raise
    def commit(self,T):
        if self.closed or T.closed or T.owner is not self or T.epoch!=self.epoch:raise ValueError("stale actual exchangeability trial")
        self.T.close();self.L.release(self.geometry)
        self.blocks=T.blocks;self.buckets=T.buckets;self.T=T.table;self.mass=T.mass;self.geometry=T.geometry
        self.epoch+=1;T.closed=True
    def observe(self,f,target,By,scope=None,*,owner_certified=False):
        if self.closed or not owner_certified or self.M.local and type(scope)is not bytes:raise ValueError("actual complete stopped source and scope certificate")
        from jbm_exchangeability_geometry import constant_kind
        L=self.L;M=self.M;By=pair(By,L)
        if not 0<By[0]<=By[1]<=1 or target is not None and(type(target)is not int or not 0<=target<len(M.answers)):raise ValueError("actual known stopped answer and opaque literal")
        a=constant_kind(f,M,L)
        if a is not None:
            # Entire likelihood independent of class assignments and
            # head draws; new keys can remain unborn (their marginal
            # conditional prior integrates1 for every bucket row).
            o=pair(f.old,L);p=pair(f.current,L)
            if not 0<o[0]<=o[1]<=1 or not 0<p[0]<=p[1]<=1:raise ValueError("actual old/current stopped query")
            z=_scalar(1-M.rate,L)
            if a==0:z=add(z,mul(_scalar(M.rate,L),div(o,p,L),L),L)
            self.epoch+=1;return z,z,ONE
        P=self.prepare(f,scope,owner_certified=owner_certified)
        try:T=P.stage(target,By)
        finally:P.close()
        try:self.commit(T);return T.query,T.joint,T.answer
        finally:T.close()
    def wire(self):
        """Exact portable execution state, actual model/reference bound.
        Does not charge another class-map or answer-row CP."""
        if self.closed or self.mass!=(F(1),F(1))or any(a!=b for a,b in self.T.D.values()):raise Refused("exact exchangeability state only; directed enclosure is not exact posterior")
        L=self.L;parts=[];held=0
        def put(w):
            nonlocal held
            L.charge(len(w));L.take(len(w));held+=len(w);parts.append(w)
        def blob(w):put(u(len(w)));put(w)
        try:
            put(b'JEX1'+self.M.binding()+self.reference);put(u(len(self.buckets)))
            for b in self.buckets:blob(b)
            put(u(len(self.blocks)))
            for B in self.blocks:
                put(u(0 if B.bucket is None else self.buckets.index(B.bucket)+1));put(u(len(B.keys)))
                for g,w in B.keys:put(u(g));blob(w)
            put(u(len(self.T.D)))
            for C,(w,_)in sorted(self.T.D.items()):
                put(rational(w))
                for c in C:
                    for n in c:put(u(n))
            L.take(held)
            try:return b''.join(parts)
            finally:L.release(held)
        finally:L.release(held)
    @classmethod
    def restore(cls,M,w,L,reference,*,owner_certified=False):
        if not owner_certified:raise ValueError("actual complete committed state provenance")
        R=Read(w,L)
        if R.get(4)!=b'JEX1'or R.get(32)!=M.binding()or R.get(32)!=reference:raise ValueError("actual model/reference-bound exchangeability state")
        S=cls(M,L,reference);T=Table(L);g=0
        try:
            buckets=tuple(R.get(R.uint())for _ in range(R.uint()))
            if len(set(buckets))!=len(buckets)or not M.buckets and buckets:raise ValueError("actual unique prior bucket schedule")
            B=[];seen=set()
            for _ in range(R.uint()):
                j=R.uint()
                if j>len(buckets):raise ValueError("actual bucket index")
                b=buckets[j-1]if j else None
                a=Block(b,tuple((R.uint(),R.get(R.uint()))for _ in range(R.uint())))
                for c in a.keys:
                    if c in seen or c[0]not in M.P.groups or M.bucket(c,L)!=b:raise ValueError("actual unique physical key and bucket")
                    seen.add(c)
                B.append(a)
            if M.local and B:raise ValueError("committed local scope cannot retain private keys")
            n=len(B)+len(buckets)+S.H;g=_geometry_cost(B,buckets);L.take(g)
            for _ in range(R.uint()):
                p=R.ratio();C=tuple(tuple(R.uint()for _ in range(n))for _ in range(M.K))
                if not p or C!=_canon(C)or C in T.D or any(sum(c[i]for c in C)!=len(b.keys)for i,b in enumerate(B)):raise ValueError("actual canonical occupancy state")
                for j,b in enumerate(buckets):
                    for c in C:
                        a=sum(c[i]for i,v in enumerate(B)if v.bucket==b)
                        if (M.local and a>c[len(B)+j])or(not M.local and a!=c[len(B)+j]):raise ValueError("actual conjugate birth counts")
                T.put(C,(p,p))
            if R.i!=len(w)or T.total()!=ONE:raise ValueError("actual complete normalized state")
            S.T.close();L.release(S.geometry);S.blocks=tuple(B);S.buckets=buckets;S.T=T;S.geometry=g;g=0
            if S.wire()!=w:raise ValueError("actual canonical exchangeability state")
            return S
        except BaseException:
            T.close()
            if g:L.release(g)
            S.close();raise


def _indicator(D,rows,h):
    """Onehot histogram event under actual independent reference keys.
    Sparse prefix occupancy DP, no enumeration of full label maps.
    """
    L=D.L;K=len(h);Z={(0,)*K:D.one};n=K+3;L.take(n);held=n
    try:
        for r in rows:
            W={};wh=0
            try:
                for a,z in Z.items():
                    for j,b in enumerate(a):
                        L.charge()
                        if b==h[j]:continue
                        c=a[:j]+(b+1,)+a[j+1:];y=D.mul(z,D.var(r,j))
                        if c in W:W[c]=D.add(W[c],y)
                        else:
                            L.take(n);wh+=n;W[c]=y
            except BaseException:L.release(wh);raise
            L.release(held);Z=W;held=wh
        return Z.get(h,D.zero)
    finally:L.release(held)

def _columns(C,L):
    """Distinct lexical permutations of an orbit; no duplicate labels.
    Unused for invariant gauge fallback, available when preserving the
    labelled posterior itself is actually requested.
    """
    a=list(C);k=len(a);L.take(k)
    try:
        while True:
            L.charge(k);yield tuple(a);i=k-2
            while i>=0 and a[i]>=a[i+1]:i-=1
            if i<0:return
            j=k-1
            while a[j]<=a[i]:j-=1
            a[i],a[j]=a[j],a[i];a[i+1:]=reversed(a[i+1:])
    finally:L.release(k)

def to_general(S,*,labelled=False,invariant_certified=False):
    """Exact same-prior positive density DAG migration at a committed
    cut. No old raw replay, no averaging of correlated row marginals.
    For labelled=False canonical representative is an observational
    gauge ONLY for the same complete class-invariant M and interface.
    For labelled=True reconstruct symmetric actual labelled posterior.
    Either path can refuse under the combined old+new resource cap;
    the old lifted state remains untouched.
    """
    if S.closed or type(labelled)is not bool or not(labelled or invariant_certified):raise ValueError("actual complete same-model invariant or labelled posterior migration")
    from collections import Counter
    M=S.M;L=S.L;G=General(M,L,S.reference);D=G.D;cache={};held=0
    try:
        B=[D.row(1,b)for b in S.buckets]
        R=[]
        for a in S.blocks:
            r=tuple(D.row(0,M.physical(c))for c in a.keys);G.initialized.update(r);R.append(r)
        K=M.K;n=len(R);b=len(B)
        def block(i,h):
            nonlocal held
            key=(0,i,h);x=cache.get(key)
            if x is not None:return x
            z=_indicator(D,R[i],h)
            if z==D.zero:raise ArithmeticError("actual nonempty occupancy event")
            d=1
            for _ in R[i]:d=_iv(L,d,K)
            p=F(_multi(L,h),d);guard(L,p)
            z=D.mul(z,D.constant(_scalar(1/p,L)));a=5+len(h);L.take(a);held+=a;cache[key]=z
            return z
        def row(r,h):
            nonlocal held
            if not any(h):return D.one
            key=(1,r,h);z=cache.get(key)
            if z is not None:return z
            p=D.prior_moment(r,h)
            if not p>0:raise ArithmeticError("actual positive Dirichlet moment")
            z=D.mul(D.monomial(((r,h),)),D.constant(_scalar(1/p,L)))
            a=5+len(h);L.take(a);held+=a;cache[key]=z;return z
        out=D.zero
        for C,w in S.T.D.items():
            if labelled:
                p=_multi(L,tuple(Counter(C).values()))
                w=div(w,_scalar(p,L),L);X=_columns(C,L)
            else:X=iter((C,))
            for c in X:
                z=D.constant(w)
                for i in range(n):z=D.mul(z,block(i,tuple(a[i]for a in c)))
                for j,r in enumerate(B):z=D.mul(z,row(r,tuple(a[n+j]for a in c)))
                if S.H:
                    for j,r in enumerate(G.H):z=D.mul(z,row(r,c[j][n+b:]))
                out=D.add(out,z)
        if D.scopes[out]:
            # Each conditional density above integrates exactly 1;
            # S.mass is the actual common sum of state weights.
            # Directed endpoints are enclosures of that same mass.
            G.B.components=(Component(out,D.scopes[out],S.mass),)
            G.B._check(G.B.components)
        return G
    except BaseException:G.close();raise
    finally:L.release(held)
