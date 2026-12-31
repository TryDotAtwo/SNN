"""Exact tied interval/weight likelihood and finite globally certified search.
Temporal candidate may be a persistent latent expert with fixed other masses.
"""
from fractions import Fraction as F
from collections import Counter,defaultdict
from bisect import bisect_left
from dataclasses import dataclass
from math import prod
import heapq
import mixture_power as P
from temporal_positions import Trace,band
from temporal_hull import Extrema

def kernel(K):
    z=tuple((l,r,F(w))for l,r,w in K)
    assert all(band(l,r)and w>=0 for l,r,w in z);return z
@dataclass(frozen=True)
class Candidate:
    key:object
    K:tuple
    bits:int
    def __post_init__(self):
        object.__setattr__(self,'K',kernel(self.K));assert isinstance(self.bits,int)and self.bits>=0

class Objective:
    """Fixed observed route for all candidates, one temporal program per mixture.
    extra A,D optional preexisting positive matched/total mass (base included).
    fixed[group] is sum of other weighted expert path likelihoods, and
    ticket[group] this temporal expert's prior mass. If anchor kernel given,
    fixed must use SAME per-group normalization by anchor temporal L0.
    No hidden recomputation when state/router/base changes.
    """
    def __init__(self,traces,alpha=1,fixed=None,ticket=None,anchor=None,extra=None,hull_vertex_cap=None):
        self.traces=tuple(traces);self.alpha=F(alpha);assert self.alpha>0
        self.A=[];self.D=[];self.groups=[]
        for u,tr in enumerate(self.traces):
            assert isinstance(tr,Trace)
            for t,(q,y,b)in enumerate(tr.rows):
                a,d=(self.alpha*b,self.alpha)if extra is None else tuple(map(F,extra[u][t]))
                assert 0<a<=d;self.A.append(a);self.D.append(d);self.groups.append((u,q))
        self.G=tuple(dict.fromkeys(self.groups));self.fixed={g:F(0 if fixed is None else fixed[g])for g in self.G}
        self.ticket={g:F(1 if ticket is None else ticket[g])for g in self.G}
        assert all(self.fixed[g]>=0 and self.ticket[g]>=0 and self.fixed[g]+self.ticket[g]>0 for g in self.G)
        self.pure=all(self.fixed[g]==0 and self.ticket[g]==1 for g in self.G)
        self.log=Counter();self.ex=[Extrema(tr,hull_vertex_cap)for tr in self.traces]
        self.anchor=tuple([F(1)]*len(self.A))
        if anchor is not None:self.anchor=self.factors(kernel(anchor),relative=False)
        self.score_cache={}
    def factors(self,K,relative=True,cache=True):
        N=[];C=[]
        for tr in self.traces:
            # Counts caches optional: scoring all large W can otherwise
            # retain O(T*#windows), charge actual cached cells separately.
            if cache:n,c=tr.weighted(K)
            else:
                n=[F(0)]*tr.T;c=[F(0)]*tr.T
                for l,r,w in K:
                    if not w:continue
                    u,v=tr.counts(l,r,cache=False)
                    for t in range(tr.T):n[t]+=w*u[t];c[t]+=w*v[t]
            N.extend(n);C.extend(c)
        out=tuple((a+c)/(d+n)for a,d,n,c in zip(self.A,self.D,N,C))
        assert all(0<x<=1 for x in out)
        self.log['evaluated_factor_cells']+=len(out)
        return tuple(x/y for x,y in zip(out,self.anchor))if relative else out
    def score_factors(self,F0,bits):
        if self.pure:
            return P.product(Counter(F0).items(),bits)
        H={g:Counter()for g in self.G}
        for g,f in zip(self.groups,F0):H[g][f]+=1
        V=[]
        for g,R in H.items():
            L=prod(f**n for f,n in R.items())
            z=self.fixed[g]+self.ticket[g]*L
            assert z>0;V.append((z,1))
        return P.product(V,bits)
    def score(self,c):
        key=c.K,c.bits
        if key not in self.score_cache:
            self.score_cache[key]=self.score_factors(self.factors(c.K,cache=False),c.bits);self.log['candidate_scores']+=1
        return self.score_cache[key]
    def rectangle(self,C):
        """Mandatory/possible age intervals and nonnegative weight ranges.
        Matched weight helps, mismatched weight hurts; componentwise
        relaxed counts produce rigorous factor extrema.
        """
        K=len(C[0].K);assert all(len(c.K)==K for c in C)
        boxes=[]
        for j in range(K):
            L=[c.K[j][0]for c in C];R=[c.K[j][1]for c in C];W=[c.K[j][2]for c in C]
            boxes.append((max(L),min(R),min(L),max(R),min(W),max(W)))
        clo=[];chi=[];mlo=[];mhi=[]
        for tr in self.traces:
            a=[F(0)]*tr.T;b=[F(0)]*tr.T;c=[F(0)]*tr.T;d=[F(0)]*tr.T
            for l,r,x,y,w,v in boxes:
                if not v:continue
                n,m=tr.counts(l,r,cache=False);N,M=tr.counts(x,y,cache=False)
                for t in range(tr.T):
                    a[t]+=w*m[t];b[t]+=v*M[t];c[t]+=w*(n[t]-m[t]);d[t]+=v*(N[t]-M[t])
            clo.extend(a);chi.extend(b);mlo.extend(c);mhi.extend(d)
        L=[];U=[]
        for a,d,l,h,m,n,z in zip(self.A,self.D,clo,chi,mlo,mhi,self.anchor):
            L.append((a+l)/(d+l+n)/z);U.append((a+h)/(d+h+m)/z)
        self.log['rectangle_factor_cells']+=len(L)
        return tuple(L),tuple(U)
    def tight(self,C,force=None,leaf_count=None):
        """Exact per-event extremes for single far-end interval varying W
        (same near age and weight). Safe for arbitrary sparse W menu.
        Returns None if unsupported or estimated work exceeds direct menu.
        """
        if any(len(c.K)!=1 for c in C):return None
        l,_,w=C[0].K[0]
        if not w or any(c.K[0][0]!=l or c.K[0][2]!=w for c in C):return None
        R=[c.K[0][1]for c in C];lo,hi=min(R),max(R)
        if hi<l:return None
        start=max(lo,l);empty=lo<l
        X=[];L=[];U=[];off=0;estimate=0
        for tr,ex in zip(self.traces,self.ex):
            rows=[];vals={}
            n,c=tr.counts(l,start,cache=False);N,M=tr.counts(l,hi,cache=False)
            for t in range(tr.T):
                a,d=self.A[off+t],self.D[off+t]
                z=(a+w*c[t])/(d+w*n[t]);v=(a+w*M[t])/(d+w*N[t])
                l0,h0=min(z,v),max(z,v)
                if empty:l0=min(l0,a/d);h0=max(h0,a/d)
                # If only matches or only misses added, endpoints are truly
                # extremal, no expensive hull/scan.
                add=M[t]-c[t];miss=(N[t]-n[t])-add
                if add and miss:
                    j0,j1,k=tr.starts(t,l,start,hi);rows.append((t,j0,j1,k,a,d,w))
                vals[t]=(l0,h0)
            G=defaultdict(list)
            for row in rows:
                t,j0,j1,k,a,d,w0=row;q,y,_=tr.rows[t];G[q,y].append(row)
            for key,rows0 in G.items():
                m=len(tr.local[key])+1;vertices=2*m*((m-1).bit_length()+1)
                direct=sum(r[2]-r[1]+1 for r in rows0)
                cost=(0 if key in ex.cache else 4*vertices)+len(rows0)*(4*(m+1).bit_length()**2+4)
                fits=key in ex.cache or ex.vertex_cap is None or ex.log['retained_hull_vertices']+vertices<=ex.vertex_cap
                estimate+=min(direct,cost)if fits else direct
            estimate+=tr.T;X.append((tr,ex,rows,vals,off));off+=tr.T
        self.log['tight_projected_work']+=estimate
        if force is None and estimate>=(len(C)if leaf_count is None else leaf_count)*len(self.A):
            self.log['tight_refused']+=1;return None
        for tr,ex,rows,vals,off in X:
            for row,(a,b) in zip(rows,ex.batch(rows,force)):
                t=row[0];x,y=vals[t];vals[t]=(min(x,a),max(y,b))
            for t in range(tr.T):
                a,b=vals[t];z=self.anchor[off+t];L.append(a/z);U.append(b/z)
        self.log['tight_factor_cells']+=len(L)
        return tuple(L),tuple(U)
    def bound(self,C,tight=True,force=None):
        bits=min(c.bits for c in C);L,U=self.rectangle(C)
        z=self.score_factors(U,bits)
        return z,L,U
    def refined(self,C,L,U,force=None,leaf_count=None):
        T=self.tight(C,force,leaf_count)
        if T is None:return None
        a,b=T;assert all(l<=x<=y<=u for l,x,y,u in zip(L,a,b,U))
        return self.score_factors(b,min(c.bits for c in C)),a,b
    def ledger(self):
        return dict(self.log,traces=[dict(t.log,cached_count_vectors=len(t.cache))for t in self.traces],
                    extrema=[dict(e.log)for e in self.ex])

class Node:
    def __init__(self,C,z,L,U):self.C=C;self.z=z;self.L=L;self.U=U
    def __lt__(self,b):return self.z>b.z

def optimize(obj,candidates,incumbent=None,tight=True,node_cap=None,force=None):
    """Exact finite feasible candidate set with actual code lengths.
    Optional node budget returns honest lower/upper, not false optimum.
    """
    M={}
    for c in candidates:
        if c.K not in M or c.bits<M[c.K].bits:M[c.K]=c
    C=tuple(M.values())
    if not C:return None,None,None,{'infeasible':True}
    best=None;ans=None;L=Counter();Q=[]
    def keep(c):
        nonlocal best,ans
        z=obj.score(c)
        if best is None or z>best:best,ans=z,c
    keep(incumbent if incumbent is not None else min(C,key=lambda c:c.bits))
    assert incumbent is None or any(incumbent.K==c.K and incumbent.bits>=c.bits for c in C)
    def add(C):
        if len(C)<=2:
            for c in C:keep(c)
            L['direct_leaf_candidates']+=len(C);return
        z,l,u=obj.bound(C)
        L['rectangle_nodes']+=1
        if z<=best:L['pruned_rectangle']+=1;return
        if l==u:
            keep(min(C,key=lambda c:c.bits));L['constant_boxes']+=1;return
        if tight:
            T=obj.refined(C,l,u,force)
            if T is not None:
                z,l,u=T;L['tight_nodes']+=1
                if z<=best:L['pruned_tight']+=1;return
                if l==u:keep(min(C,key=lambda c:c.bits));L['constant_boxes']+=1;return
        heapq.heappush(Q,Node(C,z,l,u))
    # Heterogeneous band counts cannot share rectangle coordinate box;
    # partition by count first, one model class per group.
    H=defaultdict(list)
    for c in C:H[len(c.K)].append(c)
    for C0 in H.values():add(tuple(C0))
    while Q and (node_cap is None or L['split_nodes']<node_cap):
        n=heapq.heappop(Q)
        if n.z<=best:L['queued_pruned']+=1;continue
        C0=n.C
        # Split on coordinate with most distinct values (not arbitrary
        # numerical scales mixing age and rational weight). Balance rows.
        coord=[]
        for j in range(len(C0[0].K)):
            for k in range(3):coord.append((len({c.K[j][k]for c in C0}),j,k))
        _,j,k=max(coord)
        D=sorted(C0,key=lambda c:c.K[j][k]);m=len(D)//2
        add(tuple(D[:m]));add(tuple(D[m:]));L['split_nodes']+=1
    upper=max([best]+[n.z for n in Q]);return best,ans,upper,dict(L,queued=len(Q),complete=upper<=best,objective=obj.ledger())

def sweep(obj,candidates,force=None):
    """All-grid winner, shared occurrence rank-jump sweep of constant
    per-event factor runs, vs independent two-pointer scans.
    Single fixed near and weight, arbitrary far endpoints.
    """
    C=tuple(sorted(candidates,key=lambda c:c.K[0][1]));assert C
    l,_,w=C[0].K[0]
    assert all(len(c.K)==1 and c.K[0][0]==l and c.K[0][2]==w for c in C)
    # Duplicate W can be cheapest-coded (same model). No all-pair lists.
    D={}
    for c in C:
        W=c.K[0][1]
        if W not in D or c.bits<D[W].bits:D[W]=c
    C=tuple(D[W]for W in sorted(D));W=[c.K[0][1]for c in C]
    if min(W)<l:
        # Empty windows allowed, direct exact fallback (rank jumps below
        # assume fixed near <= every far endpoint).
        force='scan'
    pairs=0
    for tr in obj.traces:
        a,c=tr.counts(l,min(W),cache=False);b,d=tr.counts(l,max(W),cache=False)
        pairs+=sum(y-x for x,y in zip(a,b))
    T=len(obj.A);K=len(C);runs=min(T*K,T+pairs)
    proj=runs*(3*(max((tr.T for tr in obj.traces),default=0)+1).bit_length()+(K+1).bit_length())
    if force=='scan'or(force is None and proj>=T*K):
        z,c=max(((obj.score(c),c)for c in C),key=lambda r:r[0])
        return z,c,{'method':'scan','projected_runs':runs,'projected_sweep_work':proj,'scan_cells':T*K,'objective':obj.ledger()}
    E=[defaultdict(Counter)for _ in range(K+1)];off=0;R=0
    for u,tr in enumerate(obj.traces):
        for t,(q,y,_)in enumerate(tr.rows):
            X=tr.Q[q];Y=tr.Y[q,y];end=bisect_left(X,t-l+1);endY=bisect_left(Y,t-l+1);i=0;g=(u,q)
            a,d,z=obj.A[off+t],obj.D[off+t],obj.anchor[off+t]
            while i<K:
                j=bisect_left(X,t-W[i]);k=bisect_left(Y,t-W[i]);n,c=end-j,endY-k
                f=(a+w*c)/(d+w*n)/z
                h=K if not j else bisect_left(W,t-X[j-1],i+1)
                assert i<h<=K
                E[i][g][f]+=1;E[h][g][f]-=1;R+=1;i=h
        off+=tr.T
    best=None;ans=None;L=Counter();H={g:Counter()for g in obj.G}
    F0=Counter();Gprod={g:F(1)for g in obj.G}
    for i,c in enumerate(C):
        for g,M0 in E[i].items():
            H[g].update(M0)
            for f,n in tuple(H[g].items()):
                assert n>=0
                if not n:del H[g][f]
            if obj.pure:F0.update(M0)
            else:
                Gprod[g]*=prod(f**n for f,n in M0.items()if n)
                L['changed_group_products']+=1
            L['sweep_factor_events']+=len(M0)
        if obj.pure:
            for f,n in tuple(F0.items()):
                assert n>=0
                if not n:del F0[f]
            z=P.product(F0.items(),c.bits)
        else:
            z=P.product(((obj.fixed[g]+obj.ticket[g]*v,1)for g,v in Gprod.items()),c.bits)
        L['sweep_active_factor_records']+=sum(len(v)for v in H.values())
        if best is None or z>best:best,ans=z,c
    return best,ans,dict(L,method='rank_jump_sweep',actual_runs=R,projected_runs=runs,projected_sweep_work=proj,scan_cells=T*K,objective=obj.ledger())

class RangeNode:
    def __init__(self,a,b,z):self.a=a;self.b=b;self.z=z
    def __lt__(self,n):return self.z>n.z

def implicit_window(obj,Wmin,Wmax,price,price_min,near=1,w=1,
                    incumbent=None,node_cap=None,tight=True,force=None):
    """Exact finite integer far-end search WITHOUT building list of W values.
    price(W) -> actual bits or None if infeasible.
    price_min(a,b) -> (feasible W, exact min bits) or None on empty feasible.
    These caller codec/constraint oracles must be exact; their own cost is
    charged (no generic cheap min-price for arbitrary callback).
    """
    assert isinstance(Wmin,int)and isinstance(Wmax,int)and 0<=Wmin<=Wmax
    w=F(w);band(near,Wmin);assert w>=0
    best=None;ans=None;Q=[];L=Counter()
    def C(W,b):return Candidate(W,((near,W,w),),b)
    def ask_price(W):
        L['price_queries']+=1;return price(W)
    def keep(W):
        nonlocal best,ans
        b=ask_price(W)
        if b is None:return
        c=C(W,b);z=obj.score(c)
        if best is None or z>best:best,ans=z,c
    root=price_min(Wmin,Wmax);L['price_min_queries']+=1
    if root is None:return None,None,None,{'infeasible':True}
    keep(root[0])
    assert ask_price(root[0])==root[1]and Wmin<=root[0]<=Wmax
    if incumbent is not None:assert Wmin<=incumbent<=Wmax and ask_price(incumbent)is not None;keep(incumbent)
    def add(a,b):
        m=price_min(a,b);L['price_min_queries']+=1
        if m is None:L['infeasible_ranges']+=1;return
        W,cost=m;assert a<=W<=b and ask_price(W)==cost
        if a==b:keep(a);return
        if b==a+1:keep(a);keep(b);return
        # Endpoints need not themselves be feasible; count envelope uses
        # whole integer range, actual cheapest feasible code applied.
        S=(C(a,cost),C(b,cost))
        z,l,u=obj.bound(S);L['rectangle_nodes']+=1
        if z<=best:L['pruned_rectangle']+=1;return
        if l==u:keep(W);L['constant_ranges']+=1;return
        if tight:
            T=obj.refined(S,l,u,force,b-a+1)
            if T is not None:
                z,l,u=T;L['tight_nodes']+=1
                if z<=best:L['pruned_tight']+=1;return
                if l==u:keep(W);L['constant_ranges']+=1;return
        heapq.heappush(Q,RangeNode(a,b,z))
    add(Wmin,Wmax)
    while Q and (node_cap is None or L['split_nodes']<node_cap):
        n=heapq.heappop(Q)
        if n.z<=best:continue
        m=(n.a+n.b)//2;add(n.a,m);add(m+1,n.b);L['split_nodes']+=1
    upper=max([best]+[n.z for n in Q]);return best,ans,upper,dict(L,complete=upper<=best,queued=len(Q),logical_W_count=Wmax-Wmin+1,objective=obj.ledger())
