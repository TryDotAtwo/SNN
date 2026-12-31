"""Complete homogeneous free-algebra Sylvester solve AZ-ZB=R.

A,B nonzero homogeneous same degree ell over Q. Sparse exact arithmetic,
no alphabet**d enumeration in the solver. All-degree homogeneous kernel
classification by rank-one tensor cuts. Signed intermediate coefficients.
"""
from fractions import Fraction as F
from itertools import product
from random import Random
from collections import Counter

class Inconsistent(ValueError):pass

def clean(P):
    return {tuple(w):F(v) for w,v in P.items() if v}
def add(*P):
    z={}
    for p in P:
        for w,v in p.items():
            t=z.get(w,F(0))+v
            if t:z[w]=t
            else:z.pop(w,None)
    return z
def scale(P,c):return {w:v*c for w,v in P.items() if v*c}
def conv(A,B):
    z={}
    for a,v in A.items():
        for b,w in B.items():
            x=a+b;t=z.get(x,F(0))+v*w
            if t:z[x]=t
            else:z.pop(x,None)
    return z
def residual(A,B,Z):return add(conv(A,Z),scale(conv(Z,B),-1))
def shape(A,B):
    A,B=clean(A),clean(B)
    if not A or not B:raise ValueError("nonzero homogeneous A,B")
    ell=len(next(iter(A)))
    if ell<1 or any(len(w)!=ell for w in A)or any(len(w)!=ell for w in B):raise ValueError("common positive homogeneous degree")
    return A,B,ell

def rank_one_cut(A,B,r,ell):
    """A=Z C and B=C Z iff nonzero homogeneous degree-r kernel.
    Sparse factor extraction and equality, missing coefficients zero.
    """
    a,alpha=next(iter(A.items()));p,c=a[:r],a[r:]
    Z={w[:r]:v for w,v in A.items()if w[r:]==c}
    C={w[r:]:v/alpha for w,v in A.items()if w[:r]==p}
    if len(Z)*len(C)!=len(A):return None
    if any(Z.get(w[:r],0)*C.get(w[r:],0)!=v for w,v in A.items()):return None
    if len(Z)*len(C)!=len(B):return None
    if any(C.get(w[:ell-r],0)*Z.get(w[ell-r:],0)!=v for w,v in B.items()):return None
    return Z,C

def all_degree_kernel(A,B):
    """Exact residues modulo ell admitting nonzero homogeneous kernel.
    Basis at d=k ell+r is A^k times the returned residual-degree Z_r.
    O(ell*(nnz A+nnz B)) sparse scans, excluding coefficient bit costs.
    """
    A,B,ell=shape(A,B);K={}
    if A==B:K[0]={():F(1)}
    for r in range(1,ell):
        p=rank_one_cut(A,B,r,ell)
        if p is not None:K[r]=p[0]
    return {"degree_modulus":ell,"residues":tuple(sorted(K)),"basis":K}

def left_extract(P,A):
    w,v=next(iter(A.items()));n=len(w)
    return {k[n:]:x/v for k,x in P.items()if k[:n]==w}
def right_extract(P,B):
    w,v=next(iter(B.items()));n=len(w)
    return {k[:-n]:x/v for k,x in P.items()if k[-n:]==w}
def left_divide(P,A):
    z=left_extract(P,A)
    if conv(A,z)!=P:raise Inconsistent("not in left product image")
    return z
def right_divide(P,B):
    z=right_extract(P,B)
    if conv(z,B)!=P:raise Inconsistent("not in right product image")
    return z

def small(A,B,R,d,ell):
    """d<ell (d=0 included). Pick a nonzero A[p,c] slice.
    Every solution lies on affine line U+t V, t=Z[p].
    Determine scalar from exact entire residual + self consistency.
    """
    w,a=next(iter(A.items()));p,c=w[:d],w[d:]
    U={x[ell:]:v/a for x,v in R.items()if x[:ell]==w}
    V={x[ell-d:]:v/a for x,v in B.items()if x[:ell-d]==c}
    want=add(R,scale(residual(A,B,U),-1));slope=residual(A,B,V)
    # (1-V[p])*t=U[p].
    x=1-V.get(p,F(0));y=U.get(p,F(0));t=None
    if x:t=y/x
    elif y:raise Inconsistent("scalar self consistency")
    if t is None and slope:
        z=next(iter(slope));t=want.get(z,F(0))/slope[z]
    if t is None:
        if want:raise Inconsistent("nonzero residual in affine null case")
        if not V or V.get(p)!=1:raise ArithmeticError("expected one-dimensional kernel")
        return U,V
    if scale(slope,t)!=want or x*t!=y:raise Inconsistent("scalar equations incompatible")
    return add(U,scale(V,t)),None

def solve(A,B,R,d,*,expand_particular=True,expand_kernel=False):
    """Return exact particular and optional 1D homogeneous kernel basis,
    or incompatible. Every solution particular+t*kernel. No search over
    possible unknown words. Input and explicit product supports charged.
    """
    A,B,ell=shape(A,B);R=clean(R)
    if not isinstance(d,int)or d<0 or any(len(w)!=ell+d for w in R):raise ValueError("residual homogeneous degree")
    original_R=R;original_d=d;stack=[];counts=Counter()
    try:
        while d>=ell:
            # P_A extracts first ell block coefficient in span(A).
            P=conv(A,left_extract(R,A))
            Q=right_divide(add(P,scale(R,-1)),B)
            if left_extract(Q,A):raise Inconsistent("orthogonal complement")
            R=left_divide(add(R,scale(residual(A,B,Q),-1)),A)
            counts["reduction_layers"]+=1
            counts["orthogonal_terms"]+=len(Q)
            stack.append(Q);d-=ell
        Z,K=small(A,B,R,d,ell)
        if residual(A,B,Z)!=R:raise ArithmeticError("small particular verification")
        if K is not None and (not K or residual(A,B,K)):raise ArithmeticError("small kernel verification")
        # Keep exact compact nested expression Q0+A(Q1+...+A Z_r).
        # Kernel is A^k K_r; no expansion required to certify ambiguity.
        particular_chain=(A,tuple(stack),Z)
        kernel_factor=None if K is None else (A,len(stack),K)
        if expand_particular:
            for Q in reversed(stack):Z=add(Q,conv(A,Z))
            if residual(A,B,Z)!=original_R or any(len(w)!=original_d for w in Z):raise ArithmeticError("particular verification")
        else:Z=None
        if expand_kernel and K is not None:
            for _ in stack:K=conv(A,K)
            if residual(A,B,K) or any(len(w)!=original_d for w in K):raise ArithmeticError("kernel verification")
        else:K=None
        return {"status":"affine"if kernel_factor is not None else"unique","particular":Z,"kernel":K,"particular_chain":particular_chain,"kernel_factor":kernel_factor,"stats":dict(counts)}
    except Inconsistent as e:return {"status":"inconsistent","reason":str(e),"stats":dict(counts)}

def dense_oracle(A,B,R,d,alphabet):
    """Independent exhaustive coefficient linear system, only tests."""
    import sympy as sp
    X=tuple(product(alphabet,repeat=d));I={};cols=[]
    for x in X:
        W={}
        for a,v in A.items():W[a+x]=W.get(a+x,F(0))+v
        for b,v in B.items():W[x+b]=W.get(x+b,F(0))-v
        W={w:v for w,v in W.items()if v};cols.append(W)
        for w in W:I.setdefault(w,len(I))
    for w in R:I.setdefault(w,len(I))
    if not I:return len(X)
    M=sp.SparseMatrix(len(I),len(X),{(I[w],j):sp.Rational(v.numerator,v.denominator)for j,W in enumerate(cols)for w,v in W.items()})
    y=sp.Matrix([sp.Rational(R.get(w,F(0)).numerator,R.get(w,F(0)).denominator)for w in I])
    try:x,free=M.gauss_jordan_solve(y)
    except ValueError:return None
    return free.rows

def controls():
    rng=Random(1987);A0=(0,1);solves=0;unique=affine=invalid=0;certs=0;max_terms=0
    def randpoly(d,max_terms=4):
        W=list(product(A0,repeat=d));rng.shuffle(W);W=W[:min(len(W),rng.randint(1,max_terms))]
        return {w:F(rng.choice((-3,-2,-1,1,2,3)),rng.randint(1,3))for w in W}
    menus=[]
    for _ in range(70):
        ell=rng.randint(1,4);A=randpoly(ell)
        mode=rng.randrange(3)
        if mode==0:B=dict(A)
        elif mode==1 and ell>1:
            r=rng.randrange(1,ell);U=randpoly(r,2);V=randpoly(ell-r,2);A,B=conv(U,V),conv(V,U)
        else:B=randpoly(ell)
        menus.append((A,B))
    for A,B in menus:
        ell=len(next(iter(A)));C=all_degree_kernel(A,B)
        for d in range(0,6):
            K=d%ell in C["residues"];rank=dense_oracle(A,B,{},d,A0)
            if rank!=(1 if K else 0):raise AssertionError("rank-one residue criterion")
            certs+=1
        for d in (rng.randrange(0,6),rng.randrange(0,6)):
            Z0=randpoly(d);R=residual(A,B,Z0)
            for T in (R,add(R,randpoly(ell+d,2))):
                D=dense_oracle(A,B,T,d,A0);z=solve(A,B,T,d,expand_kernel=True);solves+=1
                max_terms=max(max_terms,len(z.get("particular",{})))
                if D is None:
                    if z["status"]!="inconsistent":raise AssertionError("incompatibility")
                    invalid+=1
                elif D==0:
                    if z["status"]!="unique"or residual(A,B,z["particular"])!=T:raise AssertionError("unique affine solve")
                    unique+=1
                elif D==1:
                    if z["status"]!="affine"or residual(A,B,z["particular"])!=T or residual(A,B,z["kernel"]):raise AssertionError("affine solve")
                    affine+=1
                else:raise AssertionError("kernel dimension >1")
    # High degree sparse example not dense-checkable (alphabet^d support).
    A={(0,1,2):F(2),(0,2,2):F(1)};B={(1,2,0):F(2),(2,2,0):F(1)}
    d=91;Z={(0,)*d:F(7,3),(1,)*d:F(-5,2)}
    R=residual(A,B,Z);C=all_degree_kernel(A,B)
    assert C["residues"]==(1,)
    # For degree 91, an expanded kernel can have 2^30 terms.
    # Compact factor/chain solve proves compatibility/ambiguity without
    # generating the exponentially large basis.
    C91=solve(A,B,R,d,expand_particular=False)
    assert C91["status"]=="affine"and C91["kernel_factor"][1]==30 and C91["kernel"] is None
    # Nearby degree 92 is injective, with sparse particular.
    d=92;Z={(0,)*d:F(7,3),(1,)*d:F(-5,2)};R=residual(A,B,Z)
    S=solve(A,B,R,d);assert S["status"]=="unique"and S["particular"]==Z
    return dict(menus=len(menus),dense_kernel_checks=certs,inhomogeneous_checks=solves,unique=unique,affine=affine,incompatible=invalid,max_small_explicit_terms=max_terms,compact_ambiguous_degree=91,high_degree=d,high_degree_reduction_layers=S["stats"]["reduction_layers"],high_degree_input_terms=len(R))
if __name__=="__main__":
    import json
    print(json.dumps(controls(),sort_keys=True))
