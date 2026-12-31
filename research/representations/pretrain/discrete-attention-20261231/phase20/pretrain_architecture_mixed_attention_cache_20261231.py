"""Finite-probe dyadic relative-attention cache compiler. Integer difference constraints and exact arithmetic.
numpy vector path explicitly bounds integer overflow; unbounded/other kernel => use arbitrary-int fallback or exact history.
"""
from fractions import Fraction as F
from math import isqrt
import numpy as np
def check(E):
    rows=tuple(tuple(x for x in r) for r in E)
    if not rows or not rows[0] or any(len(r)!=len(rows[0]) for r in rows):raise ValueError('empty/ragged probe family')
    if any(x is not None and not isinstance(x,int) for r in rows for x in r):raise ValueError('dyadic integer exponents or None for zero')
    return rows
def solve_envelopes(lo,hi,width_budget=None,exp_budget=None):
    # Given live (or fallback exact) child envelopes lo[j][i],hi[j][i].
    # Distinct structural support must be separated BEFORE calling; None means zero for entire child/probe.
    L=check(lo);U=check(hi)
    if len(L)!=len(U) or len(L[0])!=len(U[0]):raise ValueError('shape')
    J=len(L);n=len(L[0]);I=[j for j in range(J) if any(x is not None for x in L[j])]
    if any(any((a is None)!=(b is None) or (a is not None and a>b) for a,b in zip(l,u)) for l,u in zip(L,U)):raise ValueError('bad bounds')
    if any(any(e is None for e in L[j]) for j in I):return None
    if not I:return dict(width=0,b=[0]*n,lo=[None]*J,hi=[None]*J,read=[None]*J)
    initial=max(max(U[j])-min(L[j]) for j in I)
    if exp_budget is None:exp_budget=n*initial
    if not isinstance(exp_budget,int) or exp_budget<0:raise ValueError('invalid scale range')
    # D_il=max_j hi_ji−lo_jl. Select numpy only when the entire run (not just entries) fits int64.
    lim=max(abs(x) for j in I for x in (*L[j],*U[j]))
    safe=(4*(n+2)*(initial+2*lim+1)+exp_budget)<(1<<62)
    if safe:
        D=np.full((n,n),-2*lim-1,dtype=np.int64)
        for j in I:
            D=np.maximum(D,np.asarray(U[j])[:,None]-np.asarray(L[j])[None,:])
        def feas(w):
            e=D-w;b=np.zeros(n,dtype=np.int64)
            for i in range(n):
                a=np.maximum(b,(e+b[None,:]).max(axis=1))
                if np.array_equal(a,b):return list(map(int,a))
                if int(a.max())>exp_budget:return None
                b=a
            return None # length-n improvement means positive cycle (0 paths from any vertex).
    else:
        D=[[max(U[j][i]-L[j][l] for j in I) for l in range(n)] for i in range(n)]
        def feas(w):
            b=[0]*n
            for _ in range(n):
                a=[max(b[i],max(D[i][l]-w+b[l] for l in range(n))) for i in range(n)]
                if a==b:return a
                if max(a)>exp_budget:return None
                b=a
            return None
    l=-1;r=initial if width_budget is None else min(initial,int(width_budget))
    if r<0 or feas(r) is None:return None
    while r-l>1:
        m=(l+r)//2
        if feas(m) is not None:r=m
        else:l=m
    b=feas(r);low=[None]*J;high=[None]*J
    for j in I:
        low[j]=min(L[j][i]-b[i] for i in range(n));high[j]=max(U[j][i]-b[i] for i in range(n))
        assert high[j]-low[j]<=r
    return dict(width=r,b=b,lo=low,hi=high,read=low[:])
def enc_atom(E,**kw):return solve_envelopes(E,E,**kw)
def exp2i(n):return (F(1<<n) if n>=0 else F(1,1<<(-n))) if n is not None else F(0)
def safe_width(bits,tol,contract='normalized-proxy',gate=F(1)):
    """Exactly test μ=gate times conditional attention error≤tol for integer-bit log width."""
    if not 0<=tol<=1 or not 0<=gate<=1:raise ValueError('bad tolerance or gate')
    R=1<<bits
    if gate==0:return True
    u=F(tol)/gate
    if u>=1:return True
    if contract=='binary-midpoint':return R-1<=2*u*(R+1)
    if contract=='normalized-proxy':return R*(1-u)**2<=(1+u)**2
    raise ValueError('unknown contract')
def bounds(cells,j):
    """Cell = (compiled record, dict of value => exact nonnegative gauge-weighted stored mass).
    ASSUMPTION: query-covered descriptors and totals, with exact θ-scaled buffers; outside = fallback.
    """
    low={};high={}
    for c,z in cells:
        m=exp2i(c['lo'][j]);M=exp2i(c['hi'][j])
        for y,w in z.items():
            if w<0:raise ValueError('negative mass')
            low[y]=low.get(y,0)+m*w;high[y]=high.get(y,0)+M*w
    return low,high
def infer(cells,j):
    lower,upper=bounds(cells,j);lo=sum(lower.values());hi=sum(upper.values())
    if not lo:raise ValueError('no positive query mass: caller-declared background')
    proxy={y:v/lo for y,v in lower.items()};prob={};strict=[]
    for y in lower:
        l=lower[y];u=upper[y];prob[y]=(l/(l+hi-u),u/(u+lo-l))
        if l>max((v for x,v in upper.items() if x!=y),default=0):strict.append(y)
    return dict(proxy=proxy,intervals=prob,strict_top=strict)
def hierarchy(root,candidate,combine,dominates):
    # nodes: int ID leaf or (uniqueID,children). Inputs are charged implementation states/frontiers.
    # candidate(node) returns feasible local modes (raw/exact aggregate/suff-state/certified/etc).
    # combine receives children mode tuple and must add all (including serial/parallel/shared) full execution costs.
    # dominance must be SAFE IN EVERY PARENT CONTEXT, else disable it; label shared resources in each state.
    import itertools
    if isinstance(root,int):return list(candidate(root))
    idx,kids=root;front=list(candidate(root));ch=[hierarchy(k,candidate,combine,dominates) for k in kids]
    for t in itertools.product(*ch):
        v=combine(idx,t)
        if v is None or any(dominates(p,v) for p in front):continue
        front=[p for p in front if not dominates(v,p)];front.append(v)
    return front
