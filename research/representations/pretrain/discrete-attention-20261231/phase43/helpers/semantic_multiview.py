"""Exact finite multiview latent state and unknown operation calibration.
Classical observable-operator theorem; no data and no generic finite-sample claim.
Views are declared independent given a persisted handle; not arbitrary text fragments.
"""
from fractions import Fraction as F
from itertools import product
from math import prod
import sympy as sp

def M(x):return sp.Matrix([[sp.Rational(a.numerator,a.denominator)if isinstance(a,F)else sp.Rational(a)for a in r]for r in x])
def rational(a):return F(int(a.p),int(a.q))
def rows(A):return tuple(tuple(rational(A[i,j])for j in range(A.cols))for i in range(A.rows))
def probability_columns(A):
    return A.cols>0 and A.rows>0 and all(x>=0 for x in A)and all(sum(A[:,j])==1 for j in range(A.cols))
def left_inverse(A):
    assert A.rank()==A.cols
    I=tuple(A.T.rref()[1]);assert len(I)==A.cols
    return I,A[list(I),:].inv()
def tensor(A,B,C,pi):
    A,B,C=map(M,(A,B,C));p=tuple(map(sp.Rational,pi))
    assert probability_columns(A)and probability_columns(B)and probability_columns(C)and len(p)==A.cols==B.cols==C.cols
    return tuple(rows(A*sp.diag(*[p[k]*C[z,k]for k in range(len(p))])*B.T)for z in range(C.rows))

def recover(slices):
    """Exact rational full tensor P(X,Y,Z). Minimal separated rank-k model.
    Returns positive factors with all entries revalidated or explicit failure of
    this rank/independence/separation contract (not unrestricted nonidentifiability).
    """
    X=tuple(M(s)for s in slices);assert X and all(s.shape==X[0].shape for s in X)
    assert all(a>=0 for s in X for a in s)and sum(sum(s)for s in X)==1
    A0=sum(X,sp.zeros(*X[0].shape));k=A0.rank()
    if not k:return dict(status='zero rank')
    I=tuple(A0.T.rref()[1]);J=tuple(A0.rref()[1]);Z=A0[list(I),list(J)];assert Z.det()!=0
    V=Z.inv();T=[s[list(I),list(J)]*V for s in X]
    # Simultaneously split invariant subspaces; no arbitrary separating vector.
    spaces=[sp.eye(k)]
    for a in T:
        next=[]
        for S in spaces:
            K,L=left_inverse(S);U=L*(a*S)[list(K),:]
            if a*S!=S*U:return dict(status='noncommuting/invariant failure',rank=k)
            try:eigen=U.eigenvects()
            except Exception:return dict(status='exact eigenspace unresolved',rank=k)
            n=0
            for lam,mul,VV in eigen:
                if lam.is_Rational is not True:return dict(status='nonrational spectrum under rational model',rank=k)
                if len(VV)!=mul:return dict(status='nonsemisimple observable operator',rank=k)
                n+=len(VV);next.append(S*sp.Matrix.hstack(*VV))
            if n!=S.cols:return dict(status='eigenspace incomplete',rank=k)
        spaces=next
    if any(S.cols!=1 for S in spaces):return dict(status='third-view columns not separated',rank=k,block_sizes=[S.cols for S in spaces])
    E=sp.Matrix.hstack(*spaces);assert E.det()!=0
    A=A0[:,list(J)]*V*E
    for i in range(k):
        z=sum(A[:,i])
        if not z:return dict(status='zero emission normalization',rank=k)
        A[:,i]=A[:,i]/z
    if not probability_columns(A):return dict(status='invalid recovered first view',rank=k)
    Q=A[list(I),:];L=Q.inv();W=L*A0[list(I),:];pi=tuple(sum(W[i,:])for i in range(k))
    if any(x<=0 for x in pi):return dict(status='nonpositive latent weight',rank=k)
    B=(sp.diag(*[1/x for x in pi])*W).T;C=sp.zeros(len(T),k)
    for j,a in enumerate(T):
        Z=L*a*Q
        if any(Z[r,s] for r,s in product(range(k),repeat=2)if r!=s):return dict(status='not jointly diagonal',rank=k)
        for i in range(k):C[j,i]=Z[i,i]
    if not probability_columns(B)or not probability_columns(C)or sum(pi)!=1:return dict(status='invalid recovered views',rank=k)
    if any(s!=A*sp.diag(*[pi[i]*C[j,i]for i in range(k)])*B.T for j,s in enumerate(X)):return dict(status='full tensor mismatch',rank=k)
    # Canonical gauge by distinct C columns, exact full replay.
    order=sorted(range(k),key=lambda i:tuple(C[:,i]));A=A[:,order];B=B[:,order];C=C[:,order];p=tuple(pi[i]for i in order)
    return dict(status='identified within rank-separated class',rank=k,A=rows(A),B=rows(B),C=rows(C),pi=tuple(map(rational,p)),pivot=(I,J))
def same_columns(A,B):
    """Unique alignment for a *same calibrated view with distinct emission columns*."""
    A=M(A);B=M(B)
    if A.shape!=B.shape:return None
    X=[tuple(A[:,i])for i in range(A.cols)];Y=[tuple(B[:,i])for i in range(B.cols)]
    if len(set(X))!=len(X)or set(X)!=set(Y):return None
    return tuple(Y.index(x)for x in X)

def operation_observations(views,C,mu,operation):
    """Construct exact observed joint law for supplied fixture only."""
    A=tuple(M(x)for x in views);C=M(C);R={}
    for x in product(*(range(a.rows)for a in A),range(C.rows)):
        u=x[:-1];y=x[-1];p=F(0)
        for s,m in mu.items():
            p+=F(m)*prod(rational(a[u[i],s[i]])for i,a in enumerate(A))*rational(C[y,operation[s]])
        R[x]=p
    assert sum(R.values())==1
    return R

def recover_operation(views,result,observed,stochastic=False):
    """Calibrated common-type operand views, unknown deterministic/stochastic operation.
    Exact observed complete joint law; positive-support rows only.
    Emitters revalidated, missing latent tuples explicitly unidentifiable."""
    A=tuple(M(x)for x in views);C=M(result);assert all(probability_columns(a)for a in (*A,C))
    P=tuple(left_inverse(a)for a in A);S=tuple(product(*(range(a.cols)for a in A)))
    X=tuple(product(*(range(a.rows)for a in A),range(C.rows)))
    assert set(observed)==set(X)and all(p>=0 for p in observed.values())and sum(observed.values())==1
    J={};mu={}
    for s in S:
        z=[]
        for y in range(C.rows):
            a=F(0)
            for I in product(*(range(len(i))for i,L in P)):
                key=tuple(P[j][0][i]for j,i in enumerate(I))+(y,)
                a+=observed[key]*prod(rational(P[j][1][s[j],i])for j,i in enumerate(I))
            z.append(a)
        J[s]=tuple(z);mu[s]=sum(z)
    if any(a<0 for z in J.values()for a in z)or sum(mu.values())!=1:
        return dict(status='incompatible calibrated operand law')
    # Exact full tensor validation, not only admitting pivot rows.
    for key,p in observed.items():
        u=key[:-1];y=key[-1]
        v=sum(J[s][y]*prod(rational(a[u[j],s[j]])for j,a in enumerate(A))for s in S)
        if v!=p:return dict(status='nonfactorized observed law')
    O={};unidentified=[]
    if stochastic:
        if C.rank()!=C.cols:return dict(status='result channel not invertible for stochastic transitions',mu=mu)
        I,L=left_inverse(C)
    cols=[tuple(rational(x)for x in C[:,j])for j in range(C.cols)]
    for s,v in J.items():
        if not mu[s]:unidentified.append(s);continue
        b=tuple(x/mu[s]for x in v)
        if stochastic:
            z=L*sp.Matrix([sp.Rational(b[i])for i in I])
            if any(x<0 for x in z)or sum(z)!=1 or C*z!=sp.Matrix([sp.Rational(x)for x in b]):
                return dict(status='invalid stochastic output row',tuple=s)
            O[s]=tuple(rational(x)for x in z)
        else:
            K=[j for j,c in enumerate(cols)if c==b]
            if not K:return dict(status='no deterministic matching result state',tuple=s)
            if len(K)!=1:unidentified.append(s)
            else:O[s]=K[0]
    return dict(status='identified on supported separated rows',mu=mu,operation=O,unidentified=tuple(unidentified),
                pivot_rows=tuple(I for I,L in P),contractions=len(S)*C.rows*prod(len(I)for I,L in P),
                validation_cells=len(X))

def interval_operation(views,result,observed,error):
    """Known exact calibrated views, simultaneous absolute observed-cell error
    guarantee supplied by caller. Safe rowwise deterministic op identification.
    No invented confidence or assumption empirical moments exactly factorize."""
    A=tuple(M(x)for x in views);C=M(result);P=tuple(left_inverse(a)for a in A);S=tuple(product(*(range(a.cols)for a in A)))
    assert all(probability_columns(a)for a in (*A,C))
    cols=[tuple(rational(x)for x in C[:,j])for j in range(C.cols)];rows={}
    err=F(error)if not isinstance(error,dict)else error
    for s in S:
        J=[]
        for y in range(C.rows):
            a=e=F(0)
            for I in product(*(range(len(i))for i,L in P)):
                k=tuple(P[j][0][i]for j,i in enumerate(I))+(y,)
                v=prod(rational(P[j][1][s[j],i])for j,i in enumerate(I))
                q=err[k]if isinstance(err,dict)else err;assert q>=0
                a+=v*observed[k];e+=abs(v)*q
            J.append((max(F(0),a-e),min(F(1),a+e)))
        if any(l>h for l,h in J):rows[s]=dict(status='inconsistent interval');continue
        lo=sum(l for l,h in J);hi=min(F(1),sum(h for l,h in J));K=[]
        if lo>hi:rows[s]=dict(status='inconsistent support interval');continue
        for j,c in enumerate(cols):
            l=lo;h=hi
            for v,(a,b)in zip(c,J):
                if v:l=max(l,a/v);h=min(h,b/v)
                elif a>0:l=1;h=0
            if l<=h:K.append(j)
        rows[s]=dict(status=('incompatible deterministic row'if not K else 'identified'if lo>0 and len(K)==1 else'unresolved'),candidates=tuple(K),support=(lo,hi))
    return rows

def selftest():
    A=((F(1,2),F(1,4),F(1,4)),(F(1,4),F(1,2),F(1,4)),(F(1,4),F(1,4),F(1,2)))
    B=((F(5,8),F(1,8),F(1,4)),(F(1,8),F(3,4),F(1,8)),(F(1,4),F(1,8),F(5,8)))
    C=((F(1,4),F(1,2),F(3,4)),(F(3,4),F(1,2),F(1,4)));p=(F(1,4),F(1,2),F(1,4))
    T=tensor(A,B,C,p);R=recover(T)
    assert R['status']=='identified within rank-separated class'and tensor(R['A'],R['B'],R['C'],R['pi'])==T
    ix=same_columns(A,R['A']);assert ix
    assert all(R['pi'][ix[j]]==p[j]for j in range(3))
    # Two-view counterexample: full-rank latent mixtures with same observed pair law.
    a=((F(1,4),F(3,4)),(F(3,4),F(1,4)));b=a
    c=((F(1,8),F(7,8)),(F(7,8),F(1,8)))
    d=((F(1,3),F(2,3)),(F(2,3),F(1,3)))
    assert M(a)*M(b).T/2==M(c)*M(d).T/2 and same_columns(a,c) is None
    D=tuple((i,j)for i,j in product(range(3),repeat=2)if(i,j)!=(2,1));mu={s:F(1,len(D))for s in D}
    op={s:r for s,r in zip(D,(2,0,1,1,1,0,2,0))};O=operation_observations((A,B),C,mu,op)
    V=recover_operation((A,B),C,O);assert V['operation']==op and V['unidentified']==((2,1),)
    I=interval_operation((A,B),C,O,F(1,10**6));assert all(I[s]['status']=='identified'and I[s]['candidates']==(v,)for s,v in op.items())
    assert I[2,1]['status']=='unresolved'
    # Stochastic operator recovery with full-column-rank result channel.
    Z=operation_observations((A,B),A,mu,op);W=recover_operation((A,B),A,Z,True)
    assert all(W['operation'][s]==tuple(F(i==o)for i in range(3))for s,o in op.items())
    return dict(rank=R['rank'],third_view_rank=M(C).rank(),operand_rows=len(op),unsupported=V['unidentified'],
                exact_tensor_checks=True,interval_rows=len(I),two_view_nonidentifiable=True,
                contraction_cells=V['contractions'],full_validation_cells=V['validation_cells'])
if __name__=='__main__':print(selftest())
