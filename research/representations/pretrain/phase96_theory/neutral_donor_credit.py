"""Sparse all-use neutral component credit from coarse native arc posterior.
No donor identity required. Directed posterior intervals give robust signs
and an exactly code-priced sufficient neutral scale certificate."""
from neutral_donor_grid import *

def point_interval(x):
    if isinstance(x,(tuple,list)):
        l,h=map(F,x)
    else:l=h=F(x)
    if not 0<=l<=h:raise ValueError('nonnegative posterior interval')
    return l,h

def coarse_credits(rows,cells=None):
    """Each row=(old denominator, candidate cell eligibility counts,
      iterable of (old weighted matching count, posterior joint interval,
                   candidate cell UNWEIGHTED matching counts)).
    Complete and strict censor arcs present exactly once. Counts exact;
    posterior interval verified by caller/native. Each matching arc with
    zero mass omitted or supplied all-zero; no per-onset normalization.
    Result cell -> ((Alo,Ahi),(Blo,Bhi)).
    """
    C=None if cells is None else set(cells);A=defaultdict(lambda:[F(0),F(0)]);B=defaultdict(lambda:[F(0),F(0)])
    for d,counts,arcs in rows:
        if type(d)is not int or d<=0 or (any(type(v)is not int or not 0<=v<=d for v in counts.values())or sum(counts.values())>d):raise ValueError('eligible interval counts')
        m0=m1=F(0)
        for w,posterior,M in arcs:
            lo,hi=point_interval(posterior)
            if type(w)is not int or w<0 or any(type(v)is not int or not 0<=v<=w for v in M.values())or sum(M.values())>w or(not w and hi):raise ValueError('weighted matching counts')
            if not w:continue
            m0+=lo;m1+=hi
            for c,n in M.items():
                if C is not None and c not in C:continue
                q=F(n,w);A[c][0]+=lo*q;A[c][1]+=hi*q
        for c,n in counts.items():
            if C is not None and c not in C:continue
            v=F(n,d);B[c][0]+=m0*v;B[c][1]+=m1*v
    return {c:(tuple(A[c]),tuple(B[c]))for c in sorted(set(A)|set(B)|(C or set()))}

def direction_certificate(credits,direction=None):
    # Each cell A,B may be exact number or directed (lo,hi).
    D={};g=F(0);a=F(0)
    for c,(A,B)in credits.items():
        x,y=point_interval(A);u,v=point_interval(B)
        l=x-v;h=y-u
        s=(1 if l>0 else -1 if h<0 else 0)if direction is None else direction.get(c,0)
        if s not in(-1,0,1):raise ValueError('unit direction')
        if not s:continue
        D[c]=s;g+=l if s>0 else -h;a+=y
    if direction is not None and any(c not in credits for c in direction):raise ValueError('unknown offered cell')
    return (D,g,a)if D and g>0 else None

def priced_scale(old,tree,credits,direction=None,byte_cap=None):
    """Maximize conservative analytically certified paid improvement across
    every INTEGER neutral scale for this fixed unit direction and actual
    NGD1 sparse/dense representation. Not exact Q or raw global optimum.
    A nonpositive certificate does not reject possible improvements.
    """
    V=direction_certificate(credits,direction)
    if V is None:return None,dict(reason='no certified first-order direction')
    D,G,A=V;k=2 if -1 in D.values()else 1
    def derivative(z):return -G*z*z+A*z+A*k/2
    # Exact integer bracket of continuous maximum z=s-k, no irrational
    # roots or guessed precision. For z>=right, bound nonincreasing.
    h=1
    while derivative(h)>0:h*=2
    l=0
    while h-l>1:
        m=(h+l)//2
        if derivative(m)>0:l=m
        else:h=m
    U=k+h;L=k+1
    if byte_cap is not None:
        fixed=4+len(field(old.wire()))+len(field(role_wire(role_canonical(tree))))+2
        w=byte_cap-fixed
        if w<1:return None,dict(reason='no physical scale fits')
        if (max(1,U.bit_length())+6)//7>w:U=(1<<(7*w))-1
        if U<L:return None,dict(reason='no positive-support scale fits')
    # For fixed direction, all physical widths monotone in s, s-1,
    # s-2; code is constant between the corresponding ULEB boundaries.
    P={L,U+1};t=128
    offsets={0,-1}|({-2}if -1 in D.values()else set())
    while t<=U+2:
        for a in offsets:
            z=t-a
            if L<z<=U:P.add(z)
        t*=128
    J=sorted(P);trials=[];best=None;score=None
    def bound(s):
        x=G/s-A/(2*s*(s-k))
        # ln2 in (1/2,1); positive lower uses 1, negative uses 2
        # so the bit lower remains valid on both signs.
        return x if x>=0 else 2*x
    # On any constant-price interval, unimodal lower maximum attains
    # clamped adjacent integers around exact continuous derivative zero.
    for l,r in zip(J,J[1:]):
        for s in sorted({min(max(k+h-1,l),r-1),min(max(k+h,l),r-1)}):
            X=Grid(old,s,role_canonical(tree)).replace({c:s-1+v for c,v in D.items()})
            fee=min(X.price(0),X.price(1));v=bound(s)-8*(fee-len(old.wire()))
            if byte_cap is not None and fee>byte_cap:continue
            trials.append((s,fee,str(v)))
            if score is None or v>score:best=X;score=v
    return best,dict(direction=D,G_lower=str(G),A_upper=str(A),integer_scale_max=U,fee_plateaus=len(J)-1,trials=trials,certified_paid_lower=None if score is None else str(score),strict_paid=score is not None and score>0)
