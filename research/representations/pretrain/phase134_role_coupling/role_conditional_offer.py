"""Neutral source conditional Jensen for tied monomial role operations.
One actual shared role per independent document is selected by source
conditional contrast, not arbitrary degree. Can expose higher-order
correlations when global first-order Jensen D=0. Exact directed lower,
finite amplitude proposals only; full actual contraction authority.
No source or data run.
"""
from fractions import Fraction as F
from collections import defaultdict
from math import isqrt
from dataclasses import replace
from latent_role_program import Op
from predictive_state_operations import Refused,ticks
from role_source_acquire import floor,ceil,jensen
from pim_gate_select import Edge,nearest,cap_for

def mul(A,B):
    z=tuple(a*b for a in A for b in B);return min(z),max(z)
def add(A,B):return A[0]+B[0],A[1]+B[1]
def sub(A,B):return A[0]-B[1],A[1]-B[0]
def scale(A,s):return (s*A[0],s*A[1])if s>=0 else(s*A[1],s*A[0])
def clamp(A,N):return max(-N,A[0]),min(N,A[1])
def out(A,bits):
    k=1<<bits;return F(floor(A[0]*k),k),F(ceil(A[1]*k),k)
def maxabs(A):return max(map(abs,A))
def minabs(A):return F(0)if A[0]<=0<=A[1]else min(map(abs,A))
def mean(A,D,v,certificate=None):
    if v in D:return tuple(map(F,D[v]))
    if not A[v].sign or certificate is not None and v in certificate.omitted:return F(0),F(0)
    raise Refused('actual needed paired role moment missing')

def panel(A,D,W,bits,records,certificate=None):
    """For each monomial occurrence P, neutral moment ∏m_v.
    Prefix/suffix products give B_v=Σ_{P containing v}∏_{j≠v}m_j
    in total actual incidence O(sum|P|), not all pair edges.
    If v fixed to ±1, true conditional contrast D(s)=D−m_v B_v+s B_v.
    """
    if certificate is not None and certificate.records!=A:raise ValueError('actual same graph query omission receipt')
    B={};D0=(F(0),F(0));N=0
    for R in A:
        if any(f is not None for f in R.V.folds):raise ValueError('actual default parity tied monomial, learned Fold needs signed transform')
        T=R.V.monomials(W)
        if not T:continue
        if len(T)!=1:raise ValueError('actual tied monomial only')
        P,c=T[0];m=[mean(A,D,v,certificate)for v in P]
        p=[(F(1),F(1))]
        for q in m:p.append(out(mul(p[-1],q),bits))
        D0=add(D0,p[-1]);N+=1;q=(F(1),F(1))
        for j in reversed(range(len(P))):
            v=P[j]
            if v not in B and len(B)>=records:raise Refused('actual shared conditional moment records')
            B[v]=add(B.get(v,(F(0),F(0))),out(mul(p[j],q),bits));q=out(mul(q,m[j]),bits)
            W.charge(1,len(B)+2*len(P),'actual incidence conditional source moment')
    D0=clamp(D0,N);best=None
    for v,b in B.items():
        m=mean(A,D,v,certificate);g=max(F(0),1-maxabs(m)**2)*minabs(b)**2
        if g>0 and(best is None or(g,-v)>(best[0],-best[1])):best=g,v,b,m
    if best is None:return N,D0,None,F(0)
    g,v,b,m=best
    D1=sub(D0,mul(b,m));plus=clamp(add(D1,b),N);minus=clamp(sub(D1,b),N)
    return N,D0,((plus,(1+m[0])/2),(minus,(1-m[1])/2)),g

def exp2_lower(d,bits):
    """Exact dyadic lower of 2^(d/2^bits) for d<=0. Repeated
    integer square-root constants and outward product; negligible
    tails omitted only from LOWER. No huge exact powers."""
    S=1<<bits
    if d>0:raise ValueError('actual nonpositive log difference')
    e,r=divmod(d,S);p=bits+(bits+1).bit_length()+2;K=1<<p
    if e< -p:return F(0)
    z=K;c=2*K
    for i in range(bits-1,-1,-1):
        c=isqrt(c*K)
        if r>>i&1:z=z*c//K
    return F(z,K<<(-e))

def log_mix_lower(A,bits):
    A=tuple((q,w)for q,w in A if w)
    if not A:return None
    q=max(x for x,w in A);v=sum((w*exp2_lower(x-q,bits)for x,w in A),F(0))
    return None if not v else q+ticks(v,bits)[0]

def lower(P,s,t,bits,W):
    z=0
    for N,D,conditional,g in P:
        b=jensen(N,D[0]if s>0 else-D[1],t,bits)
        if conditional is not None:
            A=[(jensen(N,q[0]if s>0 else-q[1],t,bits),w)for q,w in conditional]
            x=log_mix_lower(A,bits)
            if x is not None:b=max(b,x)
        z+=b;W.charge(1,kind='actual independent-document conditional Jensen')
    return z

def offers(M,documents,mean_docs,W,bits,field_bits,records,cp_cap=None,certificates=None):
    """Source-born finite amplitude proposals: unconditional robust
    slope and best conditional branch slopes, not a guessed grid.
    Actual conditioned lower and physical CP price for each; one
    selected independently exact full score mandatory. No exclusion
    if all lower certificates fail."""
    if len(M.ops)!=1 or M.ops[0].tag!=0 or len(M.ops[0].data)!=1 or type(field_bits)is not int or field_bits<1:raise ValueError('actual one tied monomial operation')
    P=[]
    if certificates is None:
        It=((A,D,None)for A,D in zip(documents,mean_docs,strict=True))
    else:It=zip(documents,mean_docs,certificates,strict=True)
    for A,D,C in It:P.append(panel(A,D,W,bits,records,C))
    N=sum(q[0]for q in P)
    if not N:return (),{'events':0}
    Q=[];E=Edge(F(1),False);seen=set();k=(field_bits+6)//7;mask=M.ops[0].data[0][0]
    for s in (1,-1):
        d=sum(A[0]if s>0 else-A[1]for n,A,c,g in P)
        b=sum(max((x[0]if s>0 else-x[1])for x,w in c)if c is not None else(A[0]if s>0 else-A[1])for n,A,c,g in P)
        for q in set((d/N,b/N)):
            if q<=0:continue
            for w in range(2,2*k+1):
                for a in range(max(1,w-k),min(k,w-1)+1):
                    for t in nearest(cap_for(a,field_bits),cap_for(w-a,field_bits),E,(q,q),W):
                        if s*t in seen:continue
                        seen.add(s*t);R=replace(M,ops=(Op.sparse(M.ops[0].n,((mask,s*t),)),))
                        if cp_cap is not None and len(R.old)+R.payload_bytes>cp_cap:continue
                        z=lower(P,s,t,bits,W)-8*R.payload_bytes*(1<<bits);Q.append((z,R))
    return tuple(sorted(Q,key=lambda x:(x[0],-x[1].payload_bytes),reverse=True)),dict(events=N,conditioned_docs=sum(c is not None for n,d,c,g in P),
        positive_curvature_docs=sum(g>n for n,d,c,g in P),scope='finite tied monomial conditional Jensen proposals, exact full score separate')
