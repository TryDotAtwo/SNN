"""All-partitions bicriteria covering for finite exact dyadic exponents, no benchmark-specific special cases."""
def pair_distance(x,y,B=None):
    z=[a-b for a,b in zip(x,y) if a is not None and b is not None]
    if any((a is None)!=(b is None) for a,b in zip(x,y)):return float('inf'),None
    if not z:return 0,0
    lo=min(z);hi=max(z);s=(lo+hi)//2
    if B is not None:s=max(-B,min(B,s))
    return max(hi-s,s-lo),s
def cover(W,slots,B=None,keep_span=True):
    E=check(W);cols=list(zip(*E));N=len(cols)
    if slots<1 or (B is not None and B<0):raise ValueError('need positive slots/nonnegative exponent span')
    near=[float('inf')]*N;owner=[None]*N;shift=[0]*N;centers=[];nextc=0
    while len(centers)<min(slots,N):
        centers.append(nextc)
        for i,x in enumerate(cols):
            d,s=pair_distance(x,cols[nextc],B)
            if d<near[i]:near[i]=d;owner[i]=nextc;shift[i]=s
        if max(near)==0:break
        nextc=max((i for i in range(N) if i not in centers),key=lambda i:near[i],default=None)
        if nextc is None:break
    if max(near)==float('inf'):return None # insufficient centers for incomparable positivity signatures
    G={}
    for i,c in enumerate(owner):G.setdefault((c,bool(B is not None and keep_span and shift[i]<0)),[]).append(i)
    data=[];maxwidth=0
    for _,ids in G.items():
        smin=min(shift[i] for i in ids);b=[shift[i]-smin for i in ids]
        lo=[];hi=[]
        for j in range(len(E)):
            if E[j][ids[0]] is None:lo.append(None);hi.append(None)
            else:
                a=[E[j][i]-u for i,u in zip(ids,b)];lo.append(min(a));hi.append(max(a));maxwidth=max(maxwidth,hi[-1]-lo[-1])
        data.append(dict(indices=ids,b=b,lo=lo,hi=hi,read=lo[:]))
    assert maxwidth<=2*max(near)
    if B is not None:assert all(max(a['b'])<=(1 if keep_span else 2)*B for a in data)
    return dict(cells=data,price_radius=max(near),width=maxwidth,centers=centers)
