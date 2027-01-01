"""Endogenous arbitrary-arity latent key direction from full source contrast.

At independent donor law, soft binary key s_c per physical raw feature
cell gives common-key gate
  2^(1-k) [1 + eps² Σ_{r<s}s_r s_s + higher even terms].
The constant cancels in normalized complete witness distribution.
Exact cold quadratic is observed target matching contrast MINUS full
background normalization contrast, not empirical cooccurrence.
Optional proper centered old-answer contrast supplies a mixed
first-order class/answer direction. Hard discrete class law and full
physical code/replay still authority; no local derivative exclusion.
"""
from collections import defaultdict
from fractions import Fraction as F
from math import floor,ceil
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from predictive_state_operations import Refused as WorkRefused


def poly2(N,S,L):
    """Exact coefficient of degree 2 in ∏(N_r+z S_r),
    and every partial derivative w.r.t S_r. No division; zero-support
    roles/aliases remain exact, O(k) counts not pair enumeration.
    """
    k=len(N);a=b=c=0;p=[(1,0)];q=[None]*(k+1);q[k]=(1,0);a=1
    for n,s in zip(N,S):
        L.charge();a,b,c=a*n,b*n+a*s,c*n+b*s;p.append((a,b))
    for i in range(k-1,-1,-1):
        L.charge();x,y=q[i+1];q[i]=(N[i]*x,S[i]*x+N[i]*y)
    D=[];E=[]
    for i in range(k):
        x,y=p[i];z,w=q[i+1];D.append(y*z+x*w);E.append(x*z)
    return a,b,c,tuple(D),tuple(E)


def interval_scale(x,p):
    a,b=p
    return (x*a,x*b)if x>=0 else(x*b,x*a)


def signed_mul(a,b):
    A=tuple(x*y for x in a for y in b);return min(A),max(A)


def contrast(P,signs,alpha,*,answer_terms=None):
    """Actual all-use natural-log cold coefficient and physical cell
    gradient. signs in [-1,1], tied across all feature group uses.
    answer_terms optional actual per-frame observed centered f_i(y)
    interval for proper H±=B_y(1±δ f_i), E_B f_i=0, |f_i|≤1,
    owner-certified e.g. actual raw answer event mass complement.
    No hidden internal target labels. Query and answer directions
    reported separately (no invented scalar weights).
    """
    if not P.sealed or not 0<F(alpha)<1:raise ValueError('actual complete independent donor panel and proper gate')
    signs={c:F(v)for c,v in signs.items()}
    if any(c not in P.post or not -1<=v<=1 for c,v in signs.items()):raise ValueError('actual finite tied key signs')
    A=None if answer_terms is None else tuple(tuple(map(F,a))for a in answer_terms)
    if A is not None and (len(A)!=len(P.frames)or any(len(a)!=2 or not -1<=a[0]<=a[1]<=1 for a in A)):
        raise ValueError('actual complete proper centered answer contrast packet')
    L=P.L;W=P.W;S0=P.S;alpha=F(alpha);G=defaultdict(lambda:[0,0]);H=defaultdict(lambda:[0,0]);raw=[0,0];ans=[0,0];arena=Arena(L)
    def put(D,k,x,n):
        if k not in D:arena.add(3)
        a,b=x;D[k][0]+=floor(n*a*S0);D[k][1]+=ceil(n*b*S0)
    def total(D,x,n):
        D[0]+=floor(n*x[0]*S0);D[1]+=ceil(n*x[1]*S0)
    try:
        for i,f in enumerate(P.frames):
            k=f.k;R=f.roles;T=[];U=[]
            for D in R:
                W.charge(1+len(D)*k,kind='actual latent key cold signed sufficient counts')
                n=[0]*k;s=[F(0)]*k
                for c,v in D.items():
                    w=signs.get(c,F(-1))
                    for j,x in enumerate(v):n[j]+=x;s[j]+=w*x
                T.append(n);U.append(s)
            Z=[]
            for j in range(k):Z.append(poly2(tuple(a[j]for a in T),tuple(a[j]for a in U),L))
            n=Z[0][0];h=sum(q[0]for q in Z[1:])
            if not n:continue # zero full support; actual old fallback unchanged by soft gate
            rate=F(h,n);p=(1-alpha)*f.current[0]+alpha*rate;q=(1-alpha)*f.current[1]+alpha*rate
            w=(alpha/(n*q),alpha/(n*p))
            y=sum(z[2]for z in Z[1:])-rate*Z[0][2]
            total(raw,interval_scale(y,w),f.count)
            if A is not None:
                a=signed_mul(w,A[i]);total(ans,interval_scale(sum(z[1]for z in Z[1:]),a),f.count)
            for r,D in enumerate(R):
                for c,v in D.items():
                    W.charge(1+k,kind='actual all-use linked class cold adjoint')
                    u=sum(v[j]*Z[j][3][r]for j in range(1,k))-rate*v[0]*Z[0][3][r]
                    put(G,c,interval_scale(u,w),f.count)
                    if A is not None:
                        u=sum(v[j]*Z[j][4][r]for j in range(1,k))
                        put(H,c,interval_scale(u,a),f.count)
        def result(D):return {c:(F(v[0],S0),F(v[1],S0))for c,v in D.items()}
        return dict(query=tuple(F(v,S0)for v in raw),answer=tuple(F(v,S0)for v in ans),query_gradient=result(G),answer_gradient=result(H))
    finally:arena.close()


def directions(P,alpha,seed,*,answer_terms=None):
    """Finite endogenous binary class offers. Start from an ACTUAL
    compatible demand hyperedge or prior observed partition; no
    random hidden initial label. Robust linear answer direction, then
    implicit quadratic signed gradient. Only strict directed quadratic
    progress continues iterations; other actual CP proposals may win.
    """
    seed=frozenset(seed)
    if not seed<=set(P.post):raise ValueError('actual source donor feature seed')
    s={c:F(1)for c in seed};seen=set()
    def output(s):return {c:1 for c,v in s.items()if v>0}
    def unique(s):
        z=frozenset(output(s))
        if z in seen:return None
        seen.add(z);return output(s)
    z=unique(s)
    if z is not None:yield z
    J=contrast(P,s,alpha,answer_terms=answer_terms)
    if answer_terms is not None:
        a={c:F(1)for c,(l,h)in J['answer_gradient'].items()if l>0};z=unique(a)
        if z is not None:yield z
        # Opposite gauge is equivalent for hard equality, but a
        # different proper answer head may choose the opposite sign.
        Q=contrast(P,a,alpha,answer_terms=answer_terms)
        if Q['query'][0]>J['query'][1]:s=a;J=Q
    while True:
        a={}
        for c in P.post:
            l,h=J['query_gradient'].get(c,(F(0),F(0)))
            v=F(1)if l>0 else F(-1)if h<0 else s.get(c,F(-1))
            if v>0:a[c]=v
        z=unique(a)
        if z is None:return
        yield z
        Q=contrast(P,a,alpha,answer_terms=answer_terms)
        if Q['query'][0]<=J['query'][1]:return
        s=a;J=Q

