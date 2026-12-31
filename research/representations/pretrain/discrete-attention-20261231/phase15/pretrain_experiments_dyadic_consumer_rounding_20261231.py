# Exact scalar sign and rounded consumer for sparse dyadics.
# No full common-denominator alignment. Python reference, no performance claim.
from collections import Counter

def sign(terms):
    g=Counter()
    for a,e in terms:
        g[int(e)]+=int(a)
    seq=sorted(((e,a) for e,a in g.items() if a),reverse=True)
    if not seq:return 0
    B=[0]*(len(seq)+1)
    for j in range(len(seq)-1,-1,-1):
        B[j]=max(B[j+1],abs(seq[j][1]).bit_length())
    e,C=seq[0]
    for j,(f,a) in enumerate(seq[1:],1):
        if not C:e,C=f,a;continue
        m=len(seq)-j
        R=B[j]+(m-1).bit_length()
        n=abs(C).bit_length()
        if e+n-1>=f+R:return (C>0)-(C<0)
        assert n+e-f<=R
        C=(C<<(e-f))+a;e=f
    return (C>0)-(C<0)

def round_clip(terms,lo,hi,scale=0):
    if lo>hi:raise ValueError("empty output grid")
    ts=[(int(a),int(e)+int(scale)) for a,e in terms]
    l,r=int(lo),int(hi)
    while l<r:
        t=(l+r)//2
        s=sign(ts+[(-(2*t+1),-1)])
        if s>0 or (s==0 and t>=0):l=t+1
        else:r=t
    return l

def selfcheck():
    import random
    from fractions import Fraction as F
    rng=random.Random(0)
    N=0
    for _ in range(1000):
        ts=[(rng.randint(-10000,10000),rng.randint(-40,40)) for _ in range(rng.randint(0,16))]
        a=sum((F(x)*F(2)**e for x,e in ts),F(0))
        assert sign(ts)==((a>0)-(a<0))
        for scale in (-6,0,3):
            z=a*F(2)**scale
            q=(2*abs(z).numerator+abs(z).denominator)//(2*abs(z).denominator)
            if z<0:q=-q
            for lo,hi in ((-7,7),(0,8),(-9,-3),(2,11)):
                assert round_clip(ts,lo,hi,scale)==min(hi,max(lo,q));N+=1
    # Exact cancellation/adjacent half-grid tests and impossible full exponent alignment.
    H=10**100
    for ts,w in [([(1,H),(-1,H),(1,-H)],1), ([(1,H),(-1,H),(-1,-H)],-1),
                 ([(1,H),(-2,H-1),(1,-H),(-1,-H)],0), ([(1,H),(-1,-H)],1)]:
        assert sign(ts)==w
    assert round_clip([(1,-1),(-1,-H)],-7,7)==0
    assert round_clip([(1,-1),(1,-H)],-7,7)==1
    assert round_clip([(-1,-1),(-1,-H)],-7,7)==-1
    assert round_clip([(-1,-1),(1,-H)],-7,7)==0
    print({"sign_controls":1004,"round_controls":N+4,"huge_encoded_gap":str(H)})
if __name__=='__main__':selfcheck()
