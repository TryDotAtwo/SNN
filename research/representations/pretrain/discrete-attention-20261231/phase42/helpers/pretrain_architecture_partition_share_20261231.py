"""Exact unknown hierarchical sharing topology with exchangeable CRP
over actual row lifetimes, type-multiplicity partition DP, certified
positive omitted bounds, active/closed state codec. Source-only.
"""
from fractions import Fraction as F
from collections import Counter
from itertools import product
from math import comb,factorial,prod
from pretrain_architecture_hierarchical_count_20261231 import Row,Parent,rising,rebuild,uvar,readvar

def row_type(row,n):
    n=tuple(n);A=len(row.beta);assert len(n)==A and all(isinstance(x,int)and x>=0 for x in n)
    R=[Counter()for _ in range(A)];s=1/rising(row.kappa,sum(n))
    for y,k in enumerate(n):
        if row.share:
            s*=row.share**k
            for i in range(k):R[y][(row.beta[y]+i)/row.share]+=1
        else:s*=rising(row.beta[y],k)
    return tuple(tuple(sorted(a.items()))for a in R),s
def is_empty(t):return not any(t)
def histkey(H):
    assert all(isinstance(n,int)and n>=0 for n in H.values())
    return tuple(sorted((k,n)for k,n in H.items()if n))
def size(K):return sum(n for _,n in K)
def degree(K):return sum(n*sum(m for a in t for x,m in a)for t,n in K)
def row_sup(t):return prod((1+x)**n for a in t for x,n in a)
def global_sup(K):return prod(row_sup(t)**n for t,n in K)
def block_keys(K,required=None):
    # required list of specified labelled rows' multiplicities by type.
    # Default one representative of first type, avoiding block-order counts.
    req={K[0][0]:1}if required is None else required
    n=[c for t,c in K];r=[req.get(t,0)for t,c in K]
    assert sum(r)>0 and all(0<=a<=b for a,b in zip(r,n))
    for m in product(*(range(a,b+1)for a,b in zip(r,n))):
        B=tuple((t,k)for (t,c),k in zip(K,m)if k)
        C=tuple((t,c-k)for (t,c),k in zip(K,m)if c-k)
        ways=prod(comb(c-a,k-a)for c,k,a in zip(n,m,r))
        yield B,C,ways

class Engine:
    """Exact induced distribution over row clusters; per-call interval
    caps count new DP states, block proposals, and cluster polynomial degree.
    Cache exact results only; cap is number of entries, not RAM."""
    def __init__(self,alpha,eta,cache_entries=None):
        self.alpha=tuple(map(F,alpha));self.A=len(self.alpha);self.eta=F(eta)
        assert self.A>=2 and all(x>0 for x in self.alpha)and self.eta>0
        self.cache={};self.icache={};self.cache_entries=cache_entries;self.stats=Counter()
    def save(self,D,k,x):
        if self.cache_entries is None or len(self.cache)+len(self.icache)<self.cache_entries:D[k]=x
    def prior(self,n):return rising(self.eta,n)
    def bounds(self,K,limits=None):
        K=histkey(dict(K));L={}if limits is None else limits;stats=Counter()
        def I(B):
            if B in self.icache:stats['cluster_cache_hits']+=1;return (self.icache[B],)*2
            if L.get('max_degree')is not None and degree(B)>L['max_degree']:
                stats['cluster_degree_deferred']+=1;return F(0),global_sup(B)
            R=[Counter()for _ in self.alpha]
            for t,n in B:
                for y,a in enumerate(t):
                    for x,m in a:R[y][x]+=m*n
            P=Parent(self.alpha,tuple(R),tuple(rebuild(r)for r in R));z=P.z
            stats['cluster_integrals']+=1;stats['cluster_total_degree']+=degree(B)
            self.save(self.icache,B,z);return z,z
        def W(K):
            if not K:return F(1),F(1)
            if K in self.cache:stats['state_cache_hits']+=1;return (self.cache[K],)*2
            n=size(K);prior=self.prior(n);s=global_sup(K)
            if L.get('max_states')is not None and stats['states']>=L['max_states']:
                stats['states_deferred']+=1;return F(0),prior*s
            stats['states']+=1;lo=F(0);hi=F(0);left=prior
            for B,C,ways in block_keys(K):
                if L.get('max_edges')is not None and stats['edges']>=L['max_edges']:
                    stats['edges_deferred']+=1;break
                stats['edges']+=1;k=size(B);w=ways*self.eta*factorial(k-1)
                mass=w*self.prior(n-k);left-=mass;assert left>=0
                a,b=I(B);p,q=W(C);lo+=w*a*p;hi+=w*b*q
            hi+=left*s
            assert lo<=hi<=prior*s
            if lo==hi:self.save(self.cache,K,lo)
            return lo,hi
        a,b=W(K);p=self.prior(size(K));self.stats.update(stats)
        return (a/p,b/p),dict(stats)
    def exact(self,K):
        (a,b),_=self.bounds(K);assert a==b;return a
    def cluster_exact(self,K):
        K=histkey(dict(K))
        if K in self.icache:return self.icache[K]
        R=[Counter()for _ in self.alpha]
        for t,n in K:
            for y,a in enumerate(t):
                for x,m in a:R[y][x]+=m*n
        z=Parent(self.alpha,tuple(R),tuple(rebuild(r)for r in R)).z
        self.save(self.icache,K,z);return z
    def same_cluster(self,K,a,b):
        """Two DISTINCT specified labelled rows, may share same likelihood
        type; if uninformative they must be explicitly inserted for query."""
        K=histkey(dict(K));H=Counter((a,b));assert all(dict(K).get(t,0)>=m for t,m in H.items())
        lo=F(0);n=size(K)
        for B,C,ways in block_keys(K,H):
            k=size(B);w=ways*self.eta*factorial(k-1)
            lo+=w*self.cluster_exact(B)*self.exact(C)*self.prior(n-k)
        den=self.exact(K)*self.prior(n);assert den>0
        return lo/den
    def all_share(self,K):return self.cluster_exact(K)
    def independent(self,K):return prod(self.cluster_exact(((t,1),))**n for t,n in K)

class Model:
    """Unobserved cluster labels integrated, active local row addresses
    retain actual descriptors/counts; closed type histogram (not names).
    All past informative types remain. Reopen is new lifetime."""
    def __init__(self,alpha,eta,track_evidence=True,cache_entries=None):
        self.E=Engine(alpha,eta,cache_entries);self.H=Counter();self.rows={};self.scale=F(1)if track_evidence else None
    def clone(self):
        V=object.__new__(Model);V.E=self.E;V.H=Counter(self.H);V.rows=dict(self.rows);V.scale=self.scale;return V
    def open(self,q,row):
        assert q not in self.rows and len(row.beta)==self.E.A and row.group is None
        self.rows[q]=row,(0,)*self.E.A
    def close(self,q):del self.rows[q]
    def changed(self,row,n,old=None):
        t,s=row_type(row,n);H=Counter(self.H)
        if old is not None:
            u,a=row_type(*old)
            if not is_empty(u):
                H[u]-=1;assert H[u]>=0
                if H[u]==0:del H[u]
            s/=a
        if not is_empty(t):H[t]+=1
        return H,s
    def replace(self,q,row,n):
        n=tuple(n);assert len(row.beta)==self.E.A and row.group is None
        self.H,s=self.changed(row,n,self.rows.get(q));self.rows[q]=(row,n)
        if self.scale is not None:self.scale*=s
    def observe(self,q,y):
        a,n=self.rows[q];z=list(n);z[y]+=1;self.replace(q,a,z)
    def evidence(self):
        if self.scale is None:raise ValueError('past evidence not tracked')
        return self.scale*self.E.exact(histkey(self.H))
    def law(self,q):
        a,n=self.rows[q];den=self.E.exact(histkey(self.H));assert den>0
        out=[]
        for y in range(self.E.A):
            z=list(n);z[y]+=1;H,s=self.changed(a,z,(a,n));out.append(s*self.E.exact(histkey(H))/den)
        assert sum(out,F(0))==1 and all(x>0 for x in out)
        return tuple(out)
    def law_bounds(self,q,limits,base=None):
        """Per-coordinate rigorous intervals, and optional proper common-
        submeasure approximation with TV no more than residual."""
        a,n=self.rows[q];(l,u),c=self.E.bounds(histkey(self.H),limits);st=Counter(c);out=[]
        for y in range(self.E.A):
            z=list(n);z[y]+=1;H,s=self.changed(a,z,(a,n));(p,r),c=self.E.bounds(histkey(H),limits);st.update(c)
            lo=s*p/u if u else F(0);hi=min(F(1),s*r/l)if l else F(1)
            assert lo<=hi;out.append((lo,hi))
        mass=sum(a for a,b in out);assert mass<=1<=sum(b for a,b in out)
        approx=None
        if base is not None:
            base=tuple(map(F,base));assert len(base)==self.E.A and all(x>=0 for x in base)and sum(base,F(0))==1
            approx=tuple(a+(1-mass)*b for (a,c),b in zip(out,base))
        return dict(intervals=tuple(out),common_mass=mass,TV_upper=1-mass,approximation=approx,stats=dict(st))
    def same_cluster(self,q,r):
        assert q!=r;a=row_type(*self.rows[q])[0];b=row_type(*self.rows[r])[0];H=Counter(self.H)
        for t in (a,b):
            if is_empty(t):H[t]+=1
        return self.E.same_cluster(histkey(H),a,b)
    def closed_types(self):
        H=Counter(self.H)
        for a,n in self.rows.values():
            t,s=row_type(a,n)
            if not is_empty(t):
                H[t]-=1;assert H[t]>=0
                if H[t]==0:del H[t]
        return H

def rat(x):
    x=F(x);assert x>=0;return uvar(x.numerator)+uvar(x.denominator)
def readrat(b,i):
    a,i=readvar(b,i);c,i=readvar(b,i)
    if c==0:raise ValueError('zero denominator')
    return F(a,c),i
def twire(t):return b''.join(uvar(len(R))+b''.join(rat(x)+uvar(n)for x,n in R)for R in t)
def readtype(b,i,A):
    T=[]
    for _ in range(A):
        k,i=readvar(b,i);R={}
        for j in range(k):
            x,i=readrat(b,i);n,i=readvar(b,i)
            if n<=0 or x in R:raise ValueError('bad type')
            R[x]=n
        T.append(tuple(sorted(R.items())))
    return tuple(T),i
def pack(M):
    """PT1 complete declared integer-address model/semantic state: root
    α,η, closed type multiplicities, actual active descriptors/counts,
    optional past scalar. No memoized DP or arithmetic scratch encoded."""
    E=M.E;out=b'PT1'+uvar(E.A)+b''.join(rat(x)for x in E.alpha)+rat(E.eta)
    H=M.closed_types();out+=uvar(len(H))+b''.join(twire(t)+uvar(n)for t,n in sorted(H.items()))
    out+=uvar(len(M.rows))
    for q,(a,n)in sorted(M.rows.items()):
        assert isinstance(q,int)and q>=0 and a.group is None
        out+=uvar(q)+b''.join(rat(x)for x in a.beta)+rat(a.share)+b''.join(uvar(x)for x in n)
    out+=(b'\x00'if M.scale is None else b'\x01'+rat(M.scale))
    return out
def unpack(b,cache_entries=None):
    if not b.startswith(b'PT1'):raise ValueError('magic')
    A,i=readvar(b,3);alpha=[]
    for _ in range(A):x,i=readrat(b,i);alpha.append(x)
    eta,i=readrat(b,i);M=Model(alpha,eta,False,cache_entries)
    k,i=readvar(b,i)
    for _ in range(k):
        t,i=readtype(b,i,A);n,i=readvar(b,i)
        if n<=0 or t in M.H or is_empty(t):raise ValueError('bad closed group')
        M.H[t]=n
    k,i=readvar(b,i)
    for _ in range(k):
        q,i=readvar(b,i);a=[];n=[]
        if q in M.rows:raise ValueError('duplicate address')
        for j in range(A):x,i=readrat(b,i);a.append(x)
        w,i=readrat(b,i)
        for j in range(A):x,i=readvar(b,i);n.append(x)
        M.replace(q,Row(tuple(a),w),n)
    flag=b[i];i+=1
    if flag==1:M.scale,i=readrat(b,i)
    elif flag!=0:raise ValueError('flag')
    if i!=len(b):raise ValueError('trailing bytes')
    return M
