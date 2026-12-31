"""Certified unknown-operation rows under calibrated emitter uncertainty.
Finite disjoint raw observation categories, supplied simultaneous error bounds.
No data, invented confidence, or approximate spectral acceptance.
"""
from fractions import Fraction as F
from itertools import product,combinations
from math import prod
from semantic_multiview import M,left_inverse,rational,probability_columns
import sympy as sp

def norm1(A):return max(sum(abs(x)for x in A[:,i])for i in range(A.cols))
def restrict(l,h,a,b):
    """Intersect closed rational interval [l,h] with a*x<=b."""
    if a>0:h=min(h,b/a)
    elif a<0:l=max(l,b/a)
    elif b<0:return F(1),F(0)
    return l,h

def row_feasible(J,C):
    """Exact rectangular row compatibility:
    exists mu in [0,1], proper c in C, z in J with z=mu*c.
    Piecewise linear sum-max/min test, returns witness (mu,c,z) or None.
    """
    J=tuple((F(a),F(b))for a,b in J);C=tuple((F(a),F(b))for a,b in C)
    assert len(J)==len(C)and J
    assert all(0<=a<=b<=1 for a,b in (*J,*C))
    if sum(a for a,b in C)>1 or sum(b for a,b in C)<1:return None
    l=sum(a for a,b in J);h=min(F(1),sum(b for a,b in J))
    for (a,b),(u,v)in zip(J,C):
        if v:l=max(l,a/v)
        elif a:return None
        if u:h=min(h,b/u)
    if l>h:return None
    K={l,h}
    for (a,b),(u,v)in zip(J,C):
        if u and l<a/u<h:K.add(a/u)
        if v and l<b/v<h:K.add(b/v)
    K=sorted(K)
    for x,y in zip(K,K[1:]or K):
        m=(x+y)/2;A=B=D=E=F(0)
        for (a,b),(u,v)in zip(J,C):
            if a>=m*u:A+=a
            else:B+=u
            if b<=m*v:D+=b
            else:E+=v
        # sum max<=mu and mu<=sum min
        p,q=restrict(x,y,B-1,-A);p,q=restrict(p,q,1-E,D)
        if p>q:continue
        mu=p
        low=[max(a,mu*u)for (a,b),(u,v)in zip(J,C)]
        hi=[min(b,mu*v)for (a,b),(u,v)in zip(J,C)]
        if any(a>b for a,b in zip(low,hi))or not sum(low)<=mu<=sum(hi):
            # Exact formulas must make every point in interval feasible; fail closed.
            raise AssertionError('piecewise feasibility mismatch')
        z=list(low);left=mu-sum(z)
        for i in range(len(z)):
            d=min(left,hi[i]-z[i]);z[i]+=d;left-=d
        assert not left
        if mu:c=tuple(a/mu for a in z)
        else:
            c=[a for a,b in C];r=1-sum(c)
            for i,(a,b)in enumerate(C):
                d=min(r,b-c[i]);c[i]+=d;r-=d
            assert not r;c=tuple(c)
        assert sum(c)==1 and all(a<=v<=b for v,(a,b)in zip(c,C))
        assert all(a<=v<=b and v==mu*w for v,w,(a,b)in zip(z,c,J))
        return mu,c,tuple(z)
    return None

def operation_bounds(views,result_intervals,observed,observed_error,calibration_l1):
    """Known nominal operand channel columns, actual columns within supplied per-view
    l1 error delta (max column absolute sum), empirical observed cell errors eps.
    Return rigorous rectangular bounds on J(s,y)=mu(s)C_true(y|op(s)),
    and exact rowwise deterministic compatibility against result-column intervals.
    """
    A=tuple(M(x)for x in views);assert all(probability_columns(a)for a in A)
    D=tuple(map(F,calibration_l1));assert len(D)==len(A)and min(D)>=0
    P=tuple(left_inverse(a)for a in A);Y=len(result_intervals);assert Y
    C=tuple(tuple((F(l),F(h))for l,h in z)for z in result_intervals)
    assert all(len(x)==len(C[0])for x in C)
    cols=tuple(tuple(C[y][j]for y in range(Y))for j in range(len(C[0])))
    X=tuple(product(*(range(a.rows)for a in A),range(Y)))
    assert set(observed)==set(X)and all(0<=v<=1 for v in observed.values())
    E=observed_error
    def err(k):
        e=F(E[k])if isinstance(E,dict)else F(E);assert e>=0;return e
    # Upper on true result marginal, from disjoint full observed partition.
    YM=[min(F(1),sum(observed[k]+err(k)for k in X if k[-1]==y))for y in range(Y)]
    rows={};S=tuple(product(*(range(a.cols)for a in A)))
    # Calibration left inverse nominal L, actual R=L A*; row-specific perturbation
    # entries |R[s,t]-delta_st| <= ||L[s,:]||_infty * delta_column_l1.
    for s in S:
        ce=[max(abs(rational(P[i][1][s[i],j]))for j in range(P[i][1].cols))*D[i]for i in range(len(A))]
        cerror=prod(1+e for e in ce)-1
        J=[]
        for y in range(Y):
            v=q=F(0)
            for I in product(*(range(len(i))for i,L in P)):
                k=tuple(P[j][0][i]for j,i in enumerate(I))+(y,)
                a=prod(rational(P[j][1][s[j],i])for j,i in enumerate(I))
                v+=a*observed[k];q+=abs(a)*err(k)
            q+=cerror*YM[y]
            J.append((max(F(0),v-q),min(F(1),v+q)))
        if any(l>h for l,h in J):
            rows[s]=dict(status='inconsistent projected intervals',intervals=tuple(J));continue
        K=[]
        for z,col in enumerate(cols):
            w=row_feasible(J,col)
            if w is not None:K.append(z)
        lo=sum(a for a,b in J);hi=min(F(1),sum(b for a,b in J))
        status='incompatible deterministic row'if not K else'identified'if lo>0 and len(K)==1 else'unresolved'
        rows[s]=dict(status=status,candidates=tuple(K),support=(lo,hi),intervals=tuple(J),calibration_coeff=cerror)
    return rows

def global_l1_bound(views,calibration_l1,observed_l1):
    P=tuple(left_inverse(M(x))for x in views);N=[rational(norm1(L))for _,L in P]
    assert len(N)==len(calibration_l1)
    # Kronecker induced l1 norm and full nonnegative latent joint mass1.
    return F(observed_l1)*prod(N)+prod(1+n*F(d)for n,d in zip(N,calibration_l1))-1

def vertex_feasible(J,C):
    """Independent tiny rational vertex enumeration oracle for constructed validation."""
    m=len(J);N=m+1
    # variables (mu,z0,...,z_{m-1}), one sum equality.
    eq=[F(-1),*([F(1)]*m)];A=[];B=[]
    def add(r,b):A.append(r);B.append(F(b))
    add([F(-1)]+[F(0)]*m,0);add([F(1)]+[F(0)]*m,1)
    for i,((l,u),(a,b))in enumerate(zip(J,C)):
        z=[F(0)]*N;z[i+1]=1
        add(z,u);add([-v for v in z],-l)
        p=z[:];p[0]=-b;add(p,0)
        p=[-v for v in z];p[0]=a;add(p,0)
    for I in combinations(range(len(A)),m):
        H=M([eq,*[A[i]for i in I]])
        if H.det()==0:continue
        X=H.inv()*sp.Matrix([0,*[sp.Rational(B[i])for i in I]])
        if all(sum(sp.Rational(a)*x for a,x in zip(r,X))<=sp.Rational(b)for r,b in zip(A,B)):return True
    return False

def selftest():
    import random
    rng=random.Random(294);checks=0
    for _ in range(40):
        m=rng.randrange(2,4)
        J=[];C=[]
        for i in range(m):
            a,b=sorted([F(rng.randrange(6),5),F(rng.randrange(6),5)]);J.append((a,b))
            a,b=sorted([F(rng.randrange(6),5),F(rng.randrange(6),5)]);C.append((a,b))
        assert (row_feasible(J,C)is not None)==vertex_feasible(J,C);checks+=1
    from semantic_multiview import operation_observations
    A=((F(3,4),F(1,4)),(F(1,4),F(3,4)))
    B=((F(4,5),F(1,5)),(F(1,5),F(4,5)))
    d=F(1,10000);A1=((A[0][0]-d,A[0][1]+d),(A[1][0]+d,A[1][1]-d))
    C=((F(1,5),F(4,5)),(F(4,5),F(1,5)));Cs=tuple(tuple((x-d,x+d)for x in r)for r in C)
    mu={s:F(1,4)for s in product(range(2),repeat=2)};op={(0,0):1,(0,1):0,(1,0):1,(1,1):1}
    O=operation_observations((A1,B),C,mu,op);V=operation_bounds((A,B),Cs,O,d,(2*d,F(0)))
    assert all(V[s]['status']=='identified'and V[s]['candidates']==(y,)for s,y in op.items())
    W=operation_bounds((A,B),Cs,O,F(1), (F(1),F(1)));assert all(x['status']=='unresolved'for x in W.values())
    return dict(vertex_cases=checks,robust_identified=len(V),large_error_unresolved=len(W),
                global_l1_bound=str(global_l1_bound((A,B),(2*d,F(0)),F(0))))
if __name__=='__main__':print(selftest())
