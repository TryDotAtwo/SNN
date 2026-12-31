"""Certified log-concavity specialization of exact factor bank.
All quantities are rational. Refusal simply keeps general interval/replay.
"""
from fractions import Fraction as F
from math import comb
import renew_poly as P

def derivative(p):
    d=len(p)-1
    if not d:return (F(0),)
    return tuple(d*comb(d-1,k)*(p[k+1]/comb(d,k+1)-p[k]/comb(d,k))for k in range(d))
def signed_mul(p,q):
    z=[F(0)]*(len(p)+len(q)-1)
    for i,a in enumerate(p):
        for j,b in enumerate(q):z[i+j]+=a*b
    return tuple(z)
def logconcave(p,point_count):
    # p is nonzero with nonnegative homogeneous coefficients (thus positive
    # on the open interval). A constant or affine positive law is logconcave.
    d=len(p)-1
    if d<=1:return True
    dp=derivative(p);ddp=derivative(dp)
    if max(ddp)<=0:return True
    # Sufficient certificate: coefficients of (p')^2-p p'' all nonnegative.
    # Do not pay more convolution terms than one all-grid factor evaluation
    # merely to decide whether the shortcut applies. This counts terms, not time.
    if d*d+(d+1)*(d-1)>point_count*(d+1):return False
    a=signed_mul(dp,dp);b=signed_mul(p,ddp)
    D=max(len(a),len(b))-1
    return all(x>=y for x,y in zip(P.elevate(a,D),P.elevate(b,D)))

def choose_logconcave(bank,xs,bits):
    """Smallest exact max of each fixed-byte-price group, then compare groups.
    Arbitrary uneven sorted grid; no continuous optimum extraction or rounding.
    Returns None if proof/structural-evaluation advantage unavailable.
    """
    if bank.direct:return None
    from renew_bank import cmp
    # Adjacent difference sign of log concave positive factors is monotone.
    # Split by actual code cost; no concavity assumption across price changes.
    groups=[];a=0
    while a<len(xs):
        b=a+1
        while b<len(xs) and bits[b]==bits[a]:b+=1
        groups.append((a,b));a=b
    # Worst counted comparisons: one two-point query per binary search step;
    # each group winner used once. Avoid shortcut if no guaranteed fewer calls.
    upper=sum(min(b-a,1+2*(b-a-1).bit_length())for a,b in groups)
    if upper>=len(xs):return None
    if not all(logconcave(p,len(xs))for p in bank.poly):return None
    seen={}
    def score(i):
        if i not in seen:seen[i]=bank.score(xs[i],bits[i])
        return seen[i]
    best=None
    for l,r0 in groups:
        a,b=l,r0-1
        while a<b:
            m=(a+b)//2
            if cmp(score(m+1),score(m))>0:a=m+1
            else:b=m
        s=score(a)
        q=1 if best is None else cmp(s,score(best))
        if q>0 or (q==0 and a<best):best=a
    return best,seen[best],dict(point_evals=len(seen),interval_nodes=0,
       pruned_points=len(xs)-len(seen),certified_concavity=1,price_groups=len(groups),**bank.log)
