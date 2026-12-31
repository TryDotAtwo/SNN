"""Exact parser-free repeated non-overlap incidence using SA/LCP Cartesian tree.
All raw substrings; no length cap/delimiters. Source-only checks before FIT
preflight. Numpy arrays int32 support N<2^30. Named work not a time cap."""
import numpy as np

def sa_lcp(w):
    n=len(w);assert 0<n<2**30
    r=np.frombuffer(w,dtype=np.uint8).astype(np.int32)+1;ranks=[r];k=1
    sa=np.arange(n,dtype=np.int32)
    while k<n:
        tail=np.zeros(n,np.int32);tail[:n-k]=r[k:]
        sa=np.lexsort((tail,r)).astype(np.int32)
        a,b=r[sa],tail[sa]
        rank=np.empty(n,np.int32);rank[sa]=np.r_[1,1+np.cumsum((a[1:]!=a[:-1])|(b[1:]!=b[:-1]),dtype=np.int32)]
        r=rank;ranks.append(r);k*=2
        if r[sa[-1]]==n:break
    a=sa[:-1].copy();b=sa[1:].copy();lcp=np.zeros(n-1,np.int32)
    for j in range(len(ranks)-1,-1,-1):
        k=1<<j;r=ranks[j]
        ok=(a+k<=n)&(b+k<=n)
        idx=np.flatnonzero(ok);idx=idx[r[a[idx]]==r[b[idx]]]
        a[idx]+=k;b[idx]+=k;lcp[idx]+=k
    return sa,lcp

def nonoverlap(w):
    """L[t],R[t]: maximum len of same raw prefix at t at a prior complete
    nonoverlapping occurrence, or a later nonoverlapping occurrence.
    Sum L and R exactly counts candidate read and birth incidences."""
    n=len(w)
    if n<2:return np.zeros(n,np.int32),np.zeros(n,np.int32)
    sa,lcp=sa_lcp(w)
    # Cartesian min tree of adjacent-LCP edges, n suffix leaves.
    k=n-1;left=np.full(k,-1,np.int32);right=left.copy();stack=[]
    for i,v in enumerate(lcp):
        last=-1
        while stack and lcp[stack[-1]]>v:last=stack.pop()
        if stack:right[stack[-1]]=i
        if last>=0:left[i]=last
        stack.append(i)
    root=stack[0];del stack
    # ids 0..k-1 internal; k..k+n-1 leaf; k+n sentinel depth 0.
    z=k+n;parent=np.full(z+1,z,np.int32);lo=np.zeros(z+1,np.int32);hi=lo.copy();depth=lo.copy()
    lo[k:z]=sa;hi[k:z]=sa;depth[k:z]=n-sa;depth[:k]=lcp;lo[z]=0;hi[z]=n-1
    q=[root];post=[]
    while q:
        i=q.pop();post.append(i)
        a=int(left[i]);b=int(right[i])
        if a<0:a=k+i
        else:q.append(a)
        if b<0:b=k+i+1
        else:q.append(b)
        left[i]=a;right[i]=b;parent[a]=i;parent[b]=i
    for i in reversed(post):
        a,b=left[i],right[i];lo[i]=min(lo[a],lo[b]);hi[i]=max(hi[a],hi[b])
    del left,right,post,q
    # Binary ancestor jump; leaf current infeasible at positive full length.
    # Monotone: ancestor depth decreases and available distance increases.
    jumps=[parent]
    for j in range(z.bit_length()):jumps.append(jumps[-1][jumps[-1]])
    out=[]
    for earlier in (True,False):
        cur=np.arange(k,z,dtype=np.int32)
        for anc in reversed(jumps):
            a=anc[cur];d=sa-lo[a] if earlier else hi[a]-sa
            bad=depth[a]>d;cur[bad]=a[bad]
        d=sa-lo[cur] if earlier else hi[cur]-sa
        nxt=parent[cur];best=np.maximum(d,depth[nxt])
        # At upper root depth0, distance can exceed actual suffix length
        # only if cur feasible; invariant cur infeasible guarantees d<depth.
        v=np.empty(n,np.int32);v[sa]=best;out.append(v)
    return tuple(out)

def brute(w):
    n=len(w);L=[];R=[]
    for t in range(n):
        L.append(max((l for l in range(1,n-t+1) if w[t:t+l] in w[:t]),default=0))
        R.append(max((l for l in range(1,n-t+1) if w[t:t+l] in w[t+l:]),default=0))
    return L,R

def suffix_matches(w,return_starts=False):
    """For each start a, KMP state = longest prefix of w[a:] which is a
    suffix of full w. Positive border chain gives every terminal read prefix d.
    To become strictly longer before terminal READ t=n-d, need a+d+1<=t.
    Total entry events count exact, not all copy lengths."""
    n=len(w)
    p=np.zeros(n,np.int32);u=w[::-1]
    for i in range(1,n):
        j=int(p[i-1])
        while j and u[j]!=u[i]:j=int(p[j-1])
        if u[j]==u[i]:j+=1
        p[i]=j
    dmax=0;J=0;counts={};starts={}
    for a in range(n):
        d=int(p[n-a-1])
        while d:
            if a+d+1<=n-d:
                counts[d]=counts.get(d,0)+1;J+=1;dmax=max(dmax,d)
                if return_starts:starts.setdefault(a,[]).append(d)
            d=int(p[d-1])
    out=dict(max_len=dmax,entry_incidence=J,probe_count=len(counts),counts=counts)
    if return_starts:out['starts']={a:tuple(reversed(ds)) for a,ds in starts.items()}
    return out

def build_index(w):
    L,R=nonoverlap(w);return L,R,suffix_matches(w,True)['starts']

if __name__=='__main__':
    import itertools
    n=0
    for l in range(1,10):
        for nums in itertools.product(range(2),repeat=l):
            w=bytes(nums);a,b=nonoverlap(w);x,y=brute(w)
            assert list(a)==x and list(b)==y,(w,a,b,x,y)
            q=suffix_matches(w)
            c={}
            for i in range(l):
                for d in range(1,l+1):
                    if i+d+1<=l-d and w[i:i+d]==w[l-d:]:c[d]=c.get(d,0)+1
            assert q['counts']==c,(w,q,c)
            n+=1
    print("controls",n)
