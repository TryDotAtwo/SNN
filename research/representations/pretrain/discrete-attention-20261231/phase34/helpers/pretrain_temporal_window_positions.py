"""Exact causal relative-age interval counts, no age-pair enumeration.
Age a=t-s >=1, inclusive band [l,r], current target never included.
"""
from fractions import Fraction as F
from collections import defaultdict,Counter
from bisect import bisect_left,bisect_right
from math import prod

def band(l,r):
    assert isinstance(l,int)and isinstance(r,int)and l>=1 and r>=0
    return l,r

class Trace:
    """One observed document, immutable input route q, raw outcomes y.
    b is actual fixed/causal base probability for observed y, not oracle
    for inference. No future route or target used in a prediction count.
    """
    def __init__(self,rows):
        self.rows=tuple((q,y,F(b))for q,y,b in rows);self.T=len(self.rows)
        assert all(0<b<=1 for q,y,b in self.rows)
        self.Q=defaultdict(list);self.Y=defaultdict(list);self.local=defaultdict(list);self.index=[]
        for t,(q,y,b) in enumerate(self.rows):
            i=len(self.Q[q]);self.index.append(i)
            self.Q[q].append(t);self.Y[q,y].append(t);self.local[q,y].append(i)
        self.cache={};self.log=Counter()
    @staticmethod
    def scan(P,l,r,out,log):
        a=b=0
        for i,t in enumerate(P):
            while a<len(P)and P[a]<t-r:a+=1;log['pointer_moves']+=1
            while b<len(P)and P[b]<=t-l:b+=1;log['pointer_moves']+=1
            assert a<=b<=i
            out[t]=b-a;log['target_counts']+=1
    def counts(self,l,r,cache=True):
        l,r=band(l,r)
        if l>r or not self.T:return (0,)*self.T,(0,)*self.T
        key=(l,r)
        if key in self.cache:self.log['count_cache_hits']+=1;return self.cache[key]
        N=[0]*self.T;C=[0]*self.T
        for P in self.Q.values():self.scan(P,l,r,N,self.log)
        for P in self.Y.values():self.scan(P,l,r,C,self.log)
        assert all(0<=c<=n for n,c in zip(N,C))
        z=tuple(N),tuple(C)
        if cache:self.cache[key]=z
        return z
    def window(self,W,cache=True):
        assert isinstance(W,int)and W>=0;return self.counts(1,W,cache)
    def row_rank(self,t,l,r):
        q,y,b=self.rows[t];l,r=band(l,r)
        if l>r:return 0,0
        def count(X):return bisect_right(X,t-l)-bisect_left(X,t-r)
        return count(self.Q[q]),count(self.Y[q,y])
    def starts(self,t,near,Wlo,Whi):
        """For fixed near age, far W in [Wlo,Whi], local suffix start j
        and fixed end k (exclusive). All integer start ranks realizable
        by some integer W in the interval, if query band valid."""
        assert 1<=near<=Wlo<=Whi
        q,y,b=self.rows[t];P=self.Q[q]
        end=bisect_right(P,t-near)
        return bisect_left(P,t-Whi),bisect_left(P,t-Wlo),end
    def weighted(self,kernel):
        N=[F(0)]*self.T;C=[F(0)]*self.T
        for l,r,w in kernel:
            w=F(w);assert w>=0
            if not w:continue
            n,c=self.counts(l,r)
            for t in range(self.T):N[t]+=w*n[t];C[t]+=w*c[t]
        return tuple(N),tuple(C)
    def delta_window(self,old,new):
        assert min(old,new)>=0
        if old==new:return (0,)*self.T,(0,)*self.T
        n,c=self.counts(min(old,new)+1,max(old,new))
        return (n,c)if new>old else(tuple(-x for x in n),tuple(-x for x in c))
    def delta_band(self,A,B):
        """Exact increments (new interval B minus old A) by at most
        four disjoint interval scans, not pairs."""
        a,b=band(*A);c,d=band(*B);N=[0]*self.T;C=[0]*self.T
        def diff(l,r,u,v,sign):
            if l>r:return
            X=[(l,r)]if u>v or v<l or r<u else [(l,min(r,u-1)),(max(l,v+1),r)]
            for x,y in X:
                if x>y:continue
                n,k=self.counts(x,y)
                for t in range(self.T):N[t]+=sign*n[t];C[t]+=sign*k[t]
        diff(c,d,a,b,1);diff(a,b,c,d,-1)
        return tuple(N),tuple(C)

class Ring:
    def __init__(self,H):
        assert isinstance(H,int)and H>=0
        self.H=H;self.t=0;self.v=[]
    def get(self,p):
        assert max(0,self.t-self.H)<=p<self.t
        return self.v[p%self.H]
    def append(self,x):
        if self.H:
            i=self.t%self.H
            if self.t<self.H:self.v.append(x)
            else:self.v[i]=x
        self.t+=1
    def footprint(self):return(len(self.v),self.t)

def bump(C,key,d):
    n=C.get(key,0)+d;assert n>=0
    if n:C[key]=n
    elif key in C:del C[key]

class RingCounters:
    """One raw ring shared by arbitrary fixed inclusive age bands.
    Distinct bands have sparse current n_q,c_qy, no duplicated raw deque.
    """
    def __init__(self,bands):
        self.bands=tuple(dict.fromkeys(band(*x)for x in bands));H=max((r for l,r in self.bands),default=0)
        self.ring=Ring(H);self.N={b:{}for b in self.bands};self.C={b:{}for b in self.bands}
        self.by={b:{}for b in self.bands};self.log=Counter()
    @property
    def t(self):return self.ring.t
    def update(self,b,q,y,d):
        bump(self.N[b],q,d)
        Z=self.by[b].setdefault(q,{})
        bump(Z,y,d)
        if not Z:del self.by[b][q]
        self.log['counter_updates']+=2
    def observe(self,q,y):
        t=self.t
        for l,r in self.bands:
            if l>r:continue
            p=t-r
            if p>=0:
                a,z=self.ring.get(p);self.update((l,r),a,z,-1)
            p=t+1-l
            if p>=0:
                a,z=(q,y)if p==t else self.ring.get(p)
                self.update((l,r),a,z,1)
        self.ring.append((q,y));self.log['raw_ring_appends']+=1
    def scalar(self,q,y,l,r):
        b=(l,r);self.log['scalar_reads']+=2
        return self.N[b].get(q,0),self.by[b].get(q,{}).get(y,0)
    def hist(self,q,l,r):
        b=(l,r);Z=self.by[b].get(q,{})
        self.log['histogram_cells']+=len(Z)
        return self.N[b].get(q,0),dict(Z)
    def multi_hist(self,q,B):return [self.hist(q,l,r)for l,r in B]
    def footprint(self):
        return dict(raw_ring_records=len(self.ring.v),bands=len(self.bands),
                    count_cells=sum(len(z)for z in self.N.values())+sum(len(z)for H in self.by.values()for z in H.values()))

class Posting:
    def __init__(self):self.P=[];self.h=0
    def add(self,t):self.P.append(t)
    def expire(self,t):
        assert self.P[self.h]==t;self.h+=1
        if self.h==len(self.P):return 0,False
        if self.h>=len(self.P)-self.h:
            self.P=self.P[self.h:];self.h=0
            return len(self.P),True
        return 0,True
    def size(self):return len(self.P)-self.h
    def range(self,a,b,L):
        # count binary comparisons conservatively by actual live size
        L['rank_compare_upper']+=2*(self.size()+1).bit_length()
        return bisect_left(self.P,a,self.h),bisect_right(self.P,b,self.h)
    def count(self,a,b,L):
        x,y=self.range(a,b,L);return y-x

class PostingIndex:
    """Shared ring plus q/qy occurrence lists, retains arbitrary bands up to H.
    Amortized posting compaction; no prior older than H accessible here.
    """
    def __init__(self,H):
        self.ring=Ring(H);self.Q={};self.Y={};self.symbols={};self.log=Counter()
    @property
    def t(self):return self.ring.t
    def observe(self,q,y):
        if not self.ring.H:self.ring.append((q,y));return
        t=self.t
        if t>=self.ring.H:
            a,z=self.ring.get(t-self.ring.H);p=t-self.ring.H
            for D,key in ((self.Q,a),(self.Y,(a,z))):
                moved,live=D[key].expire(p);self.log['posting_copies']+=moved;self.log['posting_expirations']+=1
                if not live:
                    del D[key]
                    if D is self.Y:
                        self.symbols[a].remove(z)
                        if not self.symbols[a]:del self.symbols[a]
        for D,key in ((self.Q,q),(self.Y,(q,y))):
            D.setdefault(key,Posting()).add(t);self.log['posting_appends']+=1
        self.symbols.setdefault(q,set()).add(y)
        self.ring.append((q,y));self.log['raw_ring_appends']+=1
    def check(self,l,r):
        l,r=band(l,r);assert r<=self.ring.H;return l,r
    def scalar(self,q,y,l,r):
        l,r=self.check(l,r)
        if l>r:return 0,0
        a,b=self.t-r,self.t-l;P=self.Q.get(q);Y=self.Y.get((q,y))
        return (P.count(a,b,self.log)if P else 0,Y.count(a,b,self.log)if Y else 0)
    def hist(self,q,l,r):
        l,r=self.check(l,r);P=self.Q.get(q)
        if l>r or P is None:return 0,{}
        a,b=self.t-r,self.t-l;i,j=P.range(a,b,self.log);n=j-i
        K=self.symbols.get(q,())
        # Actual occurrence scan length vs rank binary-search work upper.
        rank=sum(2*(self.Y[q,y].size()+1).bit_length()for y in K)
        C=Counter()
        if n<=rank:
            for k in range(i,j):
                x,y=self.ring.get(P.P[k]);assert x==q;C[y]+=1
            self.log['histogram_scan_events']+=n
        else:
            for y in K:
                c=self.Y[q,y].count(a,b,self.log)
                if c:C[y]=c
            self.log['histogram_rank_queries']+=len(K)
        assert sum(C.values())==n
        self.log['histogram_cells']+=len(C)
        return n,dict(C)
    def multi_hist(self,q,B):
        B=tuple(self.check(l,r)for l,r in B);P=self.Q.get(q)
        if not P or not B:return [(0,{})for b in B]
        V=[b for b in B if b[0]<=b[1]]
        if not V:return [(0,{})for b in B]
        K=len(self.symbols[q]);E=sorted(set(a for l,r in V for a in(l-1,r)))
        # Estimate independent route from exact q-range lengths and actual
        # live posting sizes, charge this selection work too.
        rank=sum(2*(self.Y[q,y].size()+1).bit_length()for y in self.symbols[q])
        indep=0
        for l,r in V:
            i,j=P.range(self.t-r,self.t-l,self.log);indep+=min(j-i,rank)+K
        i,j=P.range(self.t-E[-1],self.t-1,self.log)
        shared=(j-i)+K*(len(E)+len(V))
        if shared>indep:
            self.log['multi_independent']+=1;return [self.hist(q,l,r)for l,r in B]
        # Scan newest->oldest once, prefix-by-age histograms at endpoints.
        C=Counter();Z={};pos=j-1
        for a in E:
            while pos>=i and self.t-P.P[pos]<=a:
                x,y=self.ring.get(P.P[pos]);assert x==q;C[y]+=1;pos-=1;self.log['shared_scan_events']+=1
            Z[a]=dict(C);self.log['snapshot_cells']+=len(C)
        out=[]
        for l,r in B:
            if l>r:out.append((0,{}));continue
            C={y:k-Z[l-1].get(y,0)for y,k in Z[r].items()}
            C={y:n for y,n in C.items()if n};out.append((sum(C.values()),C))
            self.log['band_difference_cells']+=len(Z[r])
        self.log['multi_shared']+=1
        return out
    def footprint(self):
        return dict(raw_ring_records=len(self.ring.v),posting_live=sum(p.size()for p in self.Q.values())+sum(p.size()for p in self.Y.values()),
                    posting_allocated=sum(len(p.P)for p in self.Q.values())+sum(len(p.P)for p in self.Y.values()),
                    postings=len(self.Q)+len(self.Y))

def plan(bands,T,scalar_calls,hist_calls,max_symbols,live_pairs,position_bits,record_bits,cost=None,memory_bits=None):
    """Declared horizon/workload, explicit conservative structural ledger.
    Counts/costs supplied; no unknown-future online-optimal claim.
    costs mapping e.g counter_update,posting_update,rank,output,scan.
    Without calibrated timing cost, return Pareto/structural estimate.
    """
    B=tuple(dict.fromkeys(bands));H=max((r for l,r in B),default=0);J=len(B)
    assert T>=0 and max_symbols>=0 and live_pairs>=0
    # Every band at most two enter/expire operations per event, each two
    # counters. Index two postings insert/expire plus amortized copies.
    R=dict(counter_update=4*J*T,posting_update=0,rank=0,
           output=2*sum(scalar_calls.values())+max_symbols*sum(hist_calls.values()),scan=0,
           memory_bits=H*record_bits+J*2*live_pairs*(position_bits+record_bits))
    Q=dict(counter_update=0,posting_update=6*T,
           rank=sum(4*(H+1).bit_length()*n for n in scalar_calls.values()),
           output=max_symbols*sum(hist_calls.values()),
           scan=min(H,2*max_symbols*(H+1).bit_length())*sum(hist_calls.values()),
           memory_bits=H*record_bits+4*H*position_bits+2*live_pairs*(record_bits+position_bits))
    # memory estimate ideal payload only, not Python dictionaries/allocator.
    valid=[(k,x)for k,x in (('counter',R),('postings',Q))if memory_bits is None or x['memory_bits']<=memory_bits]
    if not valid:return None,{'counter':R,'postings':Q,'scope':'ideal payload estimates; physical cap not certified'}
    if cost is None:
        P=[k for k,x in valid if not any(k!=j and all(y[a]<=x[a]for a in x)and any(y[a]<x[a]for a in x)for j,y in valid)]
        return (P[0]if len(P)==1 else None),{'counter':R,'postings':Q,'pareto':P,'scope':'ideal payload/operation estimates, no arbitrary scalarization or physical cap proof'}
    C=cost;assert all(k in C and C[k]>=0 for k in R if k!='memory_bits')
    k,x=min(valid,key=lambda z:sum(C[a]*z[1][a]for a in C if a in z[1] and a!='memory_bits'))
    return k,{'counter':R,'postings':Q,'scope':'caller calibrated costs on structural estimates, not physical memory proof'}
