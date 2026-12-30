"""Structural support for every raw byte→separator mask, with no entity annotations.
Scope: prior completed tokens from the same document, strict current-prefix copy and
convex mixture with a fixed causal baseline. The copied reference may be ANY earlier
token: learned writes/reads can restrict, never enlarge this upper envelope.
"""
def ranges(raw):
    x=bytes(raw);n=len(x);prev=[{} for _ in x]
    for d in range(2,n):
        match=0
        for p in range(n-1,d-1,-1):
            l=p-d;match=match+1 if x[l]==x[p] else 0
            if match:
                w=min(match,d-1);a=x[l-1] if l else -1
                if w>prev[p].get(a,0):prev[p][a]=w
    out=[]
    for p,anchors in enumerate(prev):
        for a,L in anchors.items():
            req=(1<<x[p-1]) | ((1<<a) if a>=0 else 0);forbid=0;start=p
            stop=p+L
            for t in range(p,stop):
                bit=1<<x[t]
                if forbid&bit:continue
                if t>start:out.append((start,t,req,forbid))
                if req&bit:stop=t;start=stop;break
                start=t;forbid|=bit
            if start<stop:out.append((start,stop,req,forbid))
    return out

def coverage(n,records,*,present=0,absent=0,fixed=None):
    """For a complete assignment, exact positions with any possible correct copy.
    For partial assignment, exact pointwise possibility over its completions. Common
    support across all time positions need not be achievable by one global completion."""
    if fixed is not None:present=fixed;absent=~fixed
    if present&absent:raise ValueError("contradictory partial mask")
    delta=[0]*(n+1)
    for lo,hi,P,N in records:
        if P&absent or N&present:continue
        delta[lo]+=1;delta[hi]-=1
    acc=0;res=[]
    for d in delta[:-1]:acc+=d;res.append(bool(acc))
    return res

def support_masks(raws):
    """Every individual possible support event has a minimal mask of 1 or 2
    observed anchor bytes. This costs the full document scans; union across independent
    support events may need larger sets, so these are proposals, not a complete solver."""
    S=set()
    for x in raws:
        for a,b,P,N in ranges(x):S.add(P)
    return [tuple(i for i in range(256) if m>>i&1) for m in sorted(S)]
def literal_oracle(x,mask):
    ds=set(mask);old=[];open_=b'';res=[]
    for b in x:
        res.append(any(len(t)>len(open_) and t.startswith(open_+bytes([b])) for t in old))
        if b in ds:
            if open_:old.append(open_)
            open_=b''
        else:open_+=bytes([b])
    return res

def new_pair_upper(raws,background,doc_weights=None):
    """For every doubleton D return exactly the pointwise structural-surprisal
    upper bound on positions no singleton of ANY byte type could correctly copy.
    This cohort depends on true raw bytes: do not use it as a deployment-time gate.
    It is a proposal priority (full actual likelihood still decides), not a payoff.
    """
    import math
    if doc_weights is None:doc_weights=[1.]*len(raws)
    seen={};rank={}
    if len(raws)!=len(background) or len(raws)!=len(doc_weights):raise ValueError('mismatch')
    for x,q,w in zip(raws,background,doc_weights):
        if len(x)!=len(q) or w<0 or not math.isfinite(w):raise ValueError('invalid aligned weights')
        if not w:continue
        [rank.setdefault(b,len(rank)) for b in x]
        rs=ranges(x);single=coverage(len(x),[r for r in rs if r[2].bit_count()==1]);pref=[0.]
        for y,covered in zip(q,single):
            if not 0<y<=1: raise ValueError('improper background')
            pref.append(pref[-1]+(0. if covered else -w*math.log(y)))
        pair={}
        for l,r,P,N in rs:
            if P.bit_count()==2:pair.setdefault(P,[]).append((l,r))
        for P,intervals in pair.items():
            total=0.;a=b=0
            for l,r in sorted(intervals):
                if l>b:
                    total+=pref[b]-pref[a];a=l
                if r>b:b=r
            total+=pref[b]-pref[a]; seen[P]=seen.get(P,0.)+total
    ans=[]
    for P,u in seen.items():
        ds=tuple(b for b in rank if P>>b&1)
        ans.append((u,ds))
    return sorted(ans,key=lambda x:(-x[0],tuple(rank[b] for b in x[1])))
