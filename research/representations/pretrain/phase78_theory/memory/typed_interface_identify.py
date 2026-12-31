"""Population interface lower/certificates, not a finite-sample type oracle.
Observed conditional masses generally have no ordinary low-rank bound.
"""
from fractions import Fraction as F
from itertools import product
from math import comb
from latent_capture_factor import Refused,cap
def sign(x):return (x>0)-(x<0)
def shatter(P,rows):
    """Predicates (context,event,threshold) rows given exact conditional
    masses minus their thresholds; None marks absent/unknown cell.
    A found full strict sign cube is a type dimension lower bound."""
    rows=tuple(rows);m=len(rows)
    if len(set(rows))!=m or not m:raise ValueError("predicate indices")
    n=len(P[rows[0]])
    if any(len(P[i])!=n for i in rows):raise ValueError("fragment columns")
    if n<1<<m:return None
    D={}
    for j in range(n):
        z=tuple(None if P[i][j]is None else sign(P[i][j])for i in rows)
        if None not in z and 0 not in z:D.setdefault(z,j)
    return dict(lower=m,rows=rows,witness=tuple(sorted(D.items())))if len(D)==1<<m else None
def fooling(P,marks):
    """Positive event support rectangles. None is unknown, never a zero.
    Every pair of positive marks needs a certified cross zero."""
    marks=tuple(marks)
    if len(set(marks))!=len(marks):raise ValueError("distinct marks")
    for i,j in marks:
        if P[i][j]is None or P[i][j]<=0:return None
    for a,(i,j) in enumerate(marks):
        for k,l in marks[:a]:
            if P[i][l]!=0 and P[k][j]!=0:return None
    return dict(lower=len(marks),marks=marks)
def three_view(T,max_cells=None,max_trials=None):
    """Exact rational rank-revealing and simultaneous diagonal recovery.
    Needs observed *joint* tensor of independent views given one latent
    draw. No known hidden types/classes. Refusal/failed certificate not
    proof of no finite mixture. Sympy exact polynomial roots are charged
    separately as bit algebra, dimensions/cells only named cap."""
    cap(max_cells);cap(max_trials)
    T=tuple(tuple(tuple(map(F,v))for v in R)for R in T)
    if not T or not T[0]or not T[0][0]:raise ValueError("view dimensions")
    a,b,c=len(T),len(T[0]),len(T[0][0])
    if any(len(R)!=b or any(len(v)!=c or any(x<0 for x in v)for v in R)for R in T)or sum(x for R in T for v in R for x in v)!=1:raise ValueError("proper joint tensor")
    if max_cells is not None and a*b*c>max_cells:raise Refused("view tensor cell cap")
    import sympy as S
    M=S.Matrix(a,b,lambda i,j:sum(T[i][j]));_,J=M.rref();k=len(J)
    _,I=M[:,list(J)].T.rref();I=list(I);J=list(J);B=M[I,J];Bi=B.inv()
    D=[S.Matrix(k,k,lambda i,j:T[I[i]][J[j]][l])*Bi for l in range(c)]
    # Generic separating linear functional with integer powers. A pair's
    # difference polynomial has degree<=c-1; at most that many bad z.
    limit=1+comb(k,2)*(c-1);tries=0;E=None;q=None
    for z in range(limit):
        if max_trials is not None and tries>=max_trials:raise Refused("separating functional trial cap")
        tries+=1;Q=S.zeros(k)
        for l,V in enumerate(D):Q+=z**l*V
        roots=Q.charpoly().as_poly().ground_roots()
        if len(roots)!=k or any(v!=1 for v in roots.values()):continue
        V=[(Q-x*S.eye(k)).nullspace()for x in sorted(roots)]
        if any(len(v)!=1 for v in V):continue
        E=S.Matrix.hstack(*(v[0]for v in V));q=z;break
    if E is None:return dict(certified=False,rank=k,tries=tries,reason="no rational separating eigenbasis")
    A=M[:,J]*Bi*E
    for i in range(k):
        p=sum(A[:,i])
        if not p:return dict(certified=False,rank=k,tries=tries,reason="zero eigenvector mass")
        A[:,i]=A[:,i]/p
    K=A[I,:].inv()*M[I,:];w=tuple(sum(K[i,:])for i in range(k))
    if any(p<=0 for p in w):return dict(certified=False,rank=k,tries=tries,reason="nonpositive type mass")
    B=S.Matrix(b,k,lambda j,i:K[i,j]/w[i]);Ei=E.inv();C=S.zeros(c,k)
    for z,V in enumerate(D):
        W=Ei*V*E
        if any(W[i,j] for i in range(k)for j in range(k)if i!=j):return dict(certified=False,rank=k,tries=tries,reason="view slices not simultaneously diagonal")
        for i in range(k):C[z,i]=W[i,i]
    if any(x<0 for M0 in (A,B,C)for x in M0)or any(sum(M0[:,i])!=1 for M0 in (A,B,C)for i in range(k))or sum(w)!=1:return dict(certified=False,rank=k,tries=tries,reason="nonpositive/unnormalized view")
    if any(sum(w[t]*A[i,t]*B[j,t]*C[l,t]for t in range(k))!=T[i][j][l]for i,j,l in product(range(a),range(b),range(c))):return dict(certified=False,rank=k,tries=tries,reason="joint reconstruction")
    cv=lambda M0:tuple(tuple(F(x)for x in M0.row(i))for i in range(M0.rows))
    return dict(certified=True,rank=k,tries=tries,separating=q,selected_rows=I,selected_columns=J,prior=tuple(map(F,w)),views=(cv(A),cv(B),cv(C)),joint_cells=a*b*c)
