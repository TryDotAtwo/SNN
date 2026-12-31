"""Sharp sample-only reranking audit on rational i.i.d. proposals; see Hu et al., ICLR 2025."""
from fractions import Fraction as F
from decimal import Decimal as D,localcontext,ROUND_FLOOR,ROUND_CEILING
import math
def lsurv(p): # ln(1-p) without cancellation when p is small or near one
    return math.log1p(-float(p)) if p<=F(1,2) else math.log(float(1-p))
def lepow(a,k,b): # certify a**k <= b, for strict-interior rational a,b
    if k<=64:return a**k<=b
    # Equality can be decided via denominators first; no need to form giant powers.
    if k <= b.denominator.bit_length() and a.denominator**k==b.denominator:
        return a.numerator**k<=b.numerator
    prec=36
    while True:
        ends=[]
        for direction in (ROUND_FLOOR,ROUND_CEILING):
            with localcontext() as ctx:
                ctx.prec=prec;ctx.rounding=direction
                base=D(a.numerator)/D(a.denominator);v=D(1);n=k
                while n:
                    if n&1:v*=base
                    n//=2
                    if n:base*=base
                # compare to rational exactly without rounding of b
                ends.append(F(v))
        if ends[1]<=b:return True
        if ends[0]>b:return False
        prec*=2
def mink_cut(p,q):
    if q<=p:return 1
    if p==0 or q==1:return math.inf
    try:k=max(2,math.ceil(lsurv(q)/lsurv(p)))
    except (ZeroDivisionError,ValueError,OverflowError):
        # Arbitrarily small rational masses can underflow as float. Compare powers directly.
        hi=2
        while not lepow(1-p,hi,1-q):hi*=2
        lo=hi//2
        while hi-lo>1:
            j=(lo+hi)//2
            if lepow(1-p,j,1-q):hi=j
            else:lo=j
        return hi
    # Correction against exact rational inequalities. Includes decimal enclosures for giant k.
    while not lepow(1-p,k,1-q):k+=1
    while k>1 and lepow(1-p,k-1,1-q):k-=1
    return k
def cutstats(cuts,K=(1,2,4,8)):
    out=1;deficit=[F(0)]*len(K)
    for p,q in cuts:
        if p==1:continue
        out=max(out,mink_cut(p,q))
        for j,k in enumerate(K):deficit[j]=max(deficit[j],q-1+(1-p)**k)
    return out,deficit
def exact_back(rows,h):
    n,_,c=rows[()]
    v=[2*c[x]+1 for x in range(256)];d=sum(v)
    for key in (h[-1:],h):
        if key in rows:
            n,k,c=rows[key];v=[d*c[x]+k*b for x,b in enumerate(v)];d*=n+k
    return tuple(v),d
def cache_cuts(v,d,c,r):
    if not c or r==0:return []
    # q=(1-r/256)p+(r/256)*c/sum(c). Sort sparse true ratio breakpoints only.
    n=sum(c.values());inds=sorted(c,key=lambda x:F(c[x],v[x]),reverse=True)
    groups=[];p=q=0
    for t,x in enumerate(inds):
        p+=v[x];q+=c[x]
        if t+1==len(inds) or c[x]*v[inds[t+1]]!=c[inds[t+1]]*v[x]:
            P=F(p,d);Q=(256-r)*P/256+F(r*q,256*n);groups.append((P,Q))
    return groups
