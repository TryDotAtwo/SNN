"""Exact shared latent binding likelihood with uniform injective lexical names.

For source-derived binder ids b (m total), choose injective names in palette
N>=m. Conditional observations on disjoint declared emission sites factor as
(1-g_i)p_i + g_i 1[z_b in event_i]. The coefficient DP also handles zero
fallback probability or g=1. No target-selected sites, no arbitrary scope.
"""
from collections import defaultdict,Counter
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations,permutations
from math import comb,prod

def falling(n,k):
    if not 0<=k<=n:return 0
    z=1
    for j in range(k):z*=n-j
    return z

def mul(a,b,cap):
    z=[F(0)]*(min(cap,len(a)+len(b)-2)+1)
    for i,x in enumerate(a):
        if not x:continue
        for j,y in enumerate(b[:len(z)-i]):
            if y:z[i+j]+=x*y
    return tuple(z)

def pad(x,n):return tuple(x)+(F(0),)*max(0,n-len(x))
def product_polys(P,cap):
    z=(F(1),)
    for p in P:z=mul(z,p,cap)
    return z

def value(p,N):
    z=F(0)
    for i,x in enumerate(p):
        if not x:continue
        q=falling(N,i)
        if not q:raise ValueError('unfeasible matching degree')
        z+=x/q
    return z

@dataclass(frozen=True)
class Event:
    binder:int
    base:F
    gate:F
    names:tuple # exactly the finite palette names whose deterministic emission satisfies this event

def event_factors(m,events,palette=None):
    """Compute B_b,D_b,z without O(mN) and without division by zero.
    Complete-token event sets are singleton/empty; partial raw events may
    supply more names or use externally proved group membership aggregation.
    """
    if not isinstance(m,int) or m<0:raise ValueError('binder count')
    rows=defaultdict(list);palette=None if palette is None else frozenset(palette)
    for e in events:
        if not 0<=e.binder<m or not isinstance(e.base,F) or not isinstance(e.gate,F) or not 0<=e.base<=1 or not 0<=e.gate<=1:raise ValueError('event')
        names=frozenset(e.names)
        if len(names)!=len(e.names):raise ValueError('duplicate identity')
        if palette is not None and not names<=palette:raise ValueError('foreign palette identity')
        rows[e.binder].append(((1-e.gate)*e.base,e.gate,names))
    B=[F(1)]*m;D=defaultdict(dict)
    touches=0
    for b,E in rows.items():
        base=prod((x for x,g,A in E),start=F(1));B[b]=base
        relative=defaultdict(lambda:F(1));forced=None;zero_gain=F(1);positive=F(1)
        for x,g,A in E:
            if not x:
                forced=set(A) if forced is None else forced&A
                zero_gain*=g;continue
            positive*=x
            if g:
                f=1+g/x
                for z in A:relative[z]*=f;touches+=1
        if forced is None:
            for z,r in relative.items():
                d=base*(r-1)
                if d:D[z][b]=d
        else:
            for z in forced:
                d=positive*zero_gain*relative[z]
                if d:D[z][b]=d
    return tuple(B),dict(D),touches

@dataclass(frozen=True)
class Column:
    n:int
    weights:tuple # sorted (binder, exact nonnegative D)

def group_columns(N,m,D):
    """D maps explicitly observed names to sparse binder->D weights.
    Names absent from D still count in N, not emitted as zero columns."""
    if len(D)>N:raise ValueError('palette support')
    G=Counter()
    for z,row in D.items():
        weights=tuple(sorted((b,w) for b,w in row.items() if w))
        if any(not 0<=b<m or not isinstance(w,F) or w<0 for b,w in weights):raise ValueError('column weight')
        if weights:G[weights]+=1
    return tuple(Column(n,w) for w,n in sorted(G.items()))

def clean_groups(m,N,groups):
    G=Counter();count=0
    for g in groups:
        if not isinstance(g.n,int) or g.n<1:raise ValueError('capacity')
        count+=g.n;W=dict(g.weights)
        if len(W)!=len(g.weights) or any(not 0<=b<m or not isinstance(w,F) or w<0 for b,w in W.items()):raise ValueError('column')
        key=tuple(sorted((b,w) for b,w in W.items() if w))
        if key:G[key]+=g.n
    if count>N:raise ValueError('too many distinct palette labels')
    return tuple(Column(n,w) for w,n in sorted(G.items()))

def components(B,groups):
    parent=list(range(len(B)))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for g in groups:
        r=find(g.weights[0][0])
        for b,w in g.weights[1:]:parent[find(b)]=r
    C=defaultdict(list);H=defaultdict(list);used=set()
    for g in groups:
        C[find(g.weights[0][0])].append(g)
        used.update(b for b,w in g.weights)
    for b in sorted(used):H[find(b)].append(b)
    iso=prod((x for i,x in enumerate(B) if i not in used),start=F(1))
    return iso,tuple((tuple(H[k]),tuple(C[k])) for k in sorted(C))

def bounds(B,comp):
    R,G=comp;r=len(R);d=min(r,sum(g.n for g in G));S=defaultdict(F)
    for g in G:
        for b,w in g.weights:S[b]+=g.n*w
    # row-collision-relaxed polynomial upper
    U=product_polys(((B[b],S[b]) for b in R),d)
    # exact empty and singleton coefficients, including zero B rows.
    pre=[F(1)]
    for b in R:pre.append(pre[-1]*B[b])
    suf=[F(1)]*(r+1)
    for j in range(r-1,-1,-1):suf[j]=suf[j+1]*B[R[j]]
    L=(pre[-1],sum((pre[j]*S[b]*suf[j+1] for j,b in enumerate(R)),F(0))) if d else (pre[-1],)
    L=pad(L,d+1);U=pad(U,d+1)
    if pre[-1]:
        # stronger upper when baselines positive: same normalized D/B,
        # ignore row collisions instead of ignoring column collisions.
        P=(F(1),)
        for g in G:
            s=sum((w/B[b] for b,w in g.weights),F(0))
            P=mul(P,tuple(F(comb(g.n,k))*s**k for k in range(min(g.n,d)+1)),d)
        Q=pad(tuple(pre[-1]*x for x in P),d+1)
        U=tuple(min(x,y) for x,y in zip(U,Q))
    if any(x>y for x,y in zip(L,U)):raise AssertionError('bounds')
    return L,U

def estimate(comp):
    R,G=comp;r=len(R)
    # Number of transition combinations in grouped column DP, across all masks.
    rowmask=sum(sum(comb(len(g.weights),k)*2**(r-k) for k in range(min(g.n,len(g.weights))+1)) for g in G)
    # Number of transition combinations across all possible occupancy vectors.
    degrees=Counter(b for g in G for b,w in g.weights)
    cap=prod(min(g.n,len(g.weights))+1 for g in G)
    occupancy=cap*sum(1+degrees[b] for b in R)
    return {'rowmask':rowmask,'occupancy':occupancy,'rowmask_states':2**r,'occupancy_states':cap}

def rowmask_dp(B,comp):
    R,G=comp;r=len(R);idx={b:i for i,b in enumerate(R)};d=min(r,sum(g.n for g in G));D={0:F(1)};work=0;peak=1
    for g in G:
        A=[(1<<idx[b],w) for b,w in g.weights];N=defaultdict(F)
        for mask,v in D.items():
            avail=[(bit,w) for bit,w in A if not mask&bit]
            for k in range(min(g.n,len(avail))+1):
                for S in combinations(avail,k):
                    work+=1;m=mask;p=v*falling(g.n,k)
                    for bit,w in S:m|=bit;p*=w
                    N[m]+=p
        D=N;peak=max(peak,len(D))
    P=[F(0)]*(d+1)
    for mask,v in D.items():
        for i,b in enumerate(R):
            if not mask>>i&1:v*=B[b]
        P[mask.bit_count()]+=v
    return tuple(P),work,peak

def occupancy_dp(B,comp):
    R,G=comp;r=len(R);d=min(r,sum(g.n for g in G));deg=defaultdict(list)
    for j,g in enumerate(G):
        for b,w in g.weights:deg[b].append((j,w))
    D={(0,)*len(G):F(1)};work=0;peak=1
    for b in sorted(R,key=lambda b:(len(deg[b]),b)):
        N=defaultdict(F)
        for m,v in D.items():
            work+=1
            if B[b]:N[m]+=v*B[b]
            for j,w in deg[b]:
                work+=1
                left=G[j].n-m[j]
                if left:
                    a=m[:j]+(m[j]+1,)+m[j+1:]
                    N[a]+=v*left*w
        D=N;peak=max(peak,len(D))
    P=[F(0)]*(d+1)
    for m,v in D.items():P[sum(m)]+=v
    return tuple(P),work,peak

def solve(B,N,groups,transition_cap=None,threshold=None,force=None):
    """Exact or sound interval on likelihood (not normalized relative score).
    m=len(B)<=N, groups count distinct names, omitted zero columns allowed.
    Work cap: exact DP transition attempts only, NOT prep/bound arithmetic,
    physical memory/runtime or cache. Compare strict score>threshold. If no
    threshold or all arms unresolved and unlimited cap, compute exact.
    """
    B=tuple(B);m=len(B)
    if not isinstance(N,int) or N<m or any(not isinstance(x,F) or x<0 for x in B):raise ValueError('palette/B')
    if transition_cap is not None and (not isinstance(transition_cap,int) or transition_cap<0):raise ValueError('transition cap')
    groups=clean_groups(m,N,groups);iso,C=components(B,groups)
    if not iso:return {'lo':F(0),'hi':F(0),'exact':True,'decision':None if threshold is None else 'not_above' if threshold>=0 else 'above','work':0,'components':0}
    PB=[bounds(B,c) for c in C];E=[estimate(c) for c in C]
    work=0;ran=[];peak=0
    def agg(i=None,which=0):
        return product_polys((p[which] for j,p in enumerate(PB) if i!=j),m)
    def decision(lo,hi):
        if threshold is None:return None
        if lo>threshold:return 'above'
        if hi<=threshold:return 'not_above'
        return None
    while True:
        L=agg();U=agg(which=1);lo=iso*value(L,N);hi=iso*value(U,N)
        if lo==hi or decision(lo,hi):break
        feasible=[]
        for i,(l,u) in enumerate(PB):
            if l==u:continue
            if force is None:backend=min(('rowmask','occupancy'),key=lambda b:(E[i][b],E[i][b+'_states'],b))
            elif force in ('rowmask','occupancy'):backend=force
            else:raise ValueError('backend')
            cost=E[i][backend]
            if transition_cap is not None and cost>transition_cap-work:continue
            # Guaranteed scalar interval-width reduction after exactifying
            # i, worst over any coefficientwise P_i in [l,u].
            delta=iso*value(mul(tuple(y-x for x,y in zip(l,u)),agg(i,0),m),N)
            feasible.append((delta/F(cost),-cost,-i,i,backend))
        if not feasible:break
        _,_,_,i,b=max(feasible)
        P,w,p=(rowmask_dp if b=='rowmask' else occupancy_dp)(B,C[i])
        if w>E[i][b] or any(not l<=x<=u for l,x,u in zip(PB[i][0],P,PB[i][1])):raise AssertionError('DP estimate or bound')
        work+=w;peak=max(peak,p);PB[i]=(P,P);ran.append((i,b,w,p))
    return {'lo':lo,'hi':hi,'exact':lo==hi,'decision':decision(lo,hi),'work':work,'components':len(C),'grouped_columns':len(groups),'ran':tuple(ran),'peak_dp_records':peak,'estimated':tuple(E),'isolated_factor':iso}

def direct(B,N,D):
    """Tiny concrete baseline. D uses integer name ids 0..N-1."""
    ans=F(0);m=len(B);den=falling(N,m)
    if not den:raise ValueError('palette')
    for assignment in permutations(range(N),m):
        z=F(1)
        for b,n in enumerate(assignment):z*=B[b]+D.get(n,{}).get(b,F(0))
        ans+=z/den
    return ans

def iid_shared(B,N,groups):
    """Control: independent uniform assignment per binder (not injective).
    N=0 allowed only when no binders."""
    if N==0:
        if B:raise ValueError('palette')
        return F(1)
    s=[F(0)]*len(B)
    for g in groups:
        for b,w in g.weights:s[b]+=g.n*w
    return prod((b+x/N for b,x in zip(B,s)),start=F(1))

def iid_occurrence(N,events):
    """Control: independent lexical draw per occurrence."""
    if N<=0:raise ValueError('palette')
    return prod(((1-e.gate)*e.base+e.gate*F(len(set(e.names)),N) for e in events),start=F(1))
