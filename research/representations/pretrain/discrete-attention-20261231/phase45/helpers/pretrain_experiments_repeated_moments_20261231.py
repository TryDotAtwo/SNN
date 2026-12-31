"""Persistent-handle repeated witness moment identification.
Exact rational population-law compiler. No independence assumption on arbitrary raw text.
"""
from fractions import Fraction as F
from itertools import product
from math import prod
import sympy as sp
from semantic_multiview import M,rational,rows,probability_columns
from robust_operation import row_feasible

def V(a):
    a=tuple(map(F,a));return M([[x**d for x in a]for d in range(len(a))])
def row_l1(A):return tuple(sum(abs(rational(x))for x in A[i,:])for i in range(A.rows))

def separation(channel,probe_cap=None):
    """Known distinct finite proper channel columns; construct bounded scalar f.
    Integer polynomial coefficient evaluation t^j has at most pair*(m-1)
    forbidden integer t. probe_cap only limits polynomial candidates; category
    indicators always offered. No invented threshold; caller cap may defer."""
    C=M(channel);assert probability_columns(C);k=C.cols;m=C.rows
    if len({tuple(C[:,j])for j in range(k)})!=k:return dict(status='indistinguishable columns')
    maxtrials=k*(k-1)//2*max(0,m-1)+1
    if probe_cap is not None:maxtrials=min(maxtrials,probe_cap)
    best=None
    def offer(f,tag):
        nonlocal best
        a=tuple(sum(f[j]*rational(C[j,i])for j in range(m))for i in range(k))
        if len(set(a))<k:return
        L=V(a).inv();amp=max(row_l1(L));cand=(amp,sum(bool(x)for x in f),tag,f,a)
        if best is None or cand[:3]<best[:3]:best=cand
    # Cheap raw category indicators before guaranteed polynomial fallback.
    for j in range(m):offer(tuple(F(i==j)for i in range(m)),(0,j))
    for t in range(1,maxtrials+1):
        W=[t**j for j in range(m)];s=sum(W);f=tuple(F(x,s)for x in W)
        offer(f,(1,t))
    if best is None:return dict(status='unresolved within probe cap',trials=m+maxtrials)
    amp,nn,t,f,a=best
    return dict(status='separating',f=f,expectations=a,inverse_row_l1=amp,trials=m+maxtrials,choice=t)

def conditioning_lower(channel):
    """For ANY f in [0,1], scalar moment inverse row absolute sum >=
    product_j 1/TV(C_s,C_j), if scalar separates. Structural condition only,
    not a sample lower bound for other estimators."""
    C=M(channel);assert probability_columns(C);k=C.cols;R=[]
    for i in range(k):
        a=[]
        for j in range(k):
            if i==j:continue
            d=sum(abs(rational(C[y,i]-C[y,j]))for y in range(C.rows))/2
            if not d:return None
            a.append(1/d)
        R.append(prod(a))
    return tuple(R)

def moments_from(channel,pi,f,degree):
    C=M(channel);k=C.cols;p=tuple(map(F,pi));f=tuple(map(F,f))
    assert probability_columns(C)and len(p)==k and sum(p)==1 and min(p)>0
    assert len(f)==C.rows and all(0<=x<=1 for x in f)and degree>=k-1
    a=[sum(f[y]*rational(C[y,s])for y in range(C.rows))for s in range(k)]
    m=tuple(sum(p[s]*a[s]**d for s in range(k))for d in range(degree+1))
    mix=tuple(tuple(sum(p[s]*rational(C[y,s])*a[s]**d for s in range(k))for d in range(k))for y in range(C.rows))
    return m,mix

def recover(moments,mixed,f,state_cap):
    """Unknown scalar atoms+weights from moment sequence and mixed category moments.
    Externally justified upper on actual distinguishable latent states.
    Repeated observations conditionally independent given one SAME sampled handle."""
    m=tuple(map(F,moments));assert state_cap>0 and len(m)>=2*state_cap and m[0]==1
    assert all(0<=x<=1 for x in m)
    H=M([[m[i+j]for j in range(state_cap)]for i in range(state_cap)]);k=H.rank()
    if not k:return dict(status='zero rank')
    H=M([[m[i+j]for j in range(k)]for i in range(k)])
    if H.det()==0:return dict(status='singular moment pivot',rank=k)
    c=-H.inv()*sp.Matrix([sp.Rational(m[i+k])for i in range(k)])
    z=sp.Symbol('z');p=sp.Poly(z**k+sum(c[j]*z**j for j in range(k)),z,domain='QQ')
    roots=p.ground_roots()
    if len(roots)!=k or any(v!=1 or not 0<=x<=1 for x,v in roots.items()):
        return dict(status='not separated rational scalar atoms',rank=k)
    a=tuple(sorted(map(rational,roots)));L=V(a).inv();pi=tuple(map(rational,L*sp.Matrix([sp.Rational(x)for x in m[:k]])))
    if min(pi)<=0 or sum(pi)!=1 or any(sum(w*x**d for w,x in zip(pi,a))!=u for d,u in enumerate(m)):
        return dict(status='moment replay failure',rank=k)
    C=[]
    for Y in mixed:
        if len(Y)<k:return dict(status='mixed moments incomplete',rank=k)
        q=tuple(map(rational,L*sp.Matrix([sp.Rational(x)for x in Y[:k]])))
        c=tuple(x/w for x,w in zip(q,pi))
        if any(x<0 or x>1 for x in c)or any(sum(w*x*v**d for w,x,v in zip(pi,c,a))!=u for d,u in enumerate(Y)):
            return dict(status='mixed moment replay failure',rank=k)
        C.append(c)
    C=tuple(C);f=tuple(map(F,f))
    if len(f)!=len(C)or any(x<0 or x>1 for x in f)or not probability_columns(M(C))or any(sum(f[y]*C[y][s]for y in range(len(C)))!=a[s]for s in range(k)):
        return dict(status='recovered channel incompatible with scalar probe',rank=k)
    return dict(status='identified under repeated-view rank/separation premise',rank=k,a=a,pi=pi,channel=C,
                inverse_row_l1=row_l1(L),moments_used=len(m),mixed_features=len(C)*k)

def op_moment_observations(expectations,result,mu,operation):
    """Constructed exact teacher fixture, no latent labels supplied to learner."""
    A=tuple(tuple(map(F,a))for a in expectations);C=tuple(tuple(map(F,r))for r in result)
    return {(*d,y):sum(w*prod(A[i][s[i]]**d[i]for i in range(len(A)))*C[y][operation[s]]for s,w in mu.items())
            for d in product(*(range(len(a))for a in A))for y in range(len(C))}

def operation_from_moments(expectations,result,observed,error=None):
    """One feature degree per DISTINCT sampled input handle, not argument occurrence.
    Recover deterministic op rows with supported μ and distinct result columns.
    Optional supplied simultaneous error yields safe row interval certification.
    """
    A=tuple(tuple(map(F,a))for a in expectations);C=tuple(tuple(map(F,r))for r in result);assert probability_columns(M(C))
    assert all(len(set(a))==len(a)for a in A)
    L=tuple(V(a).inv()for a in A);S=tuple(product(*(range(len(a))for a in A)));D=S
    assert set(observed)=={(*d,y)for d in D for y in range(len(C))}
    cols=tuple(tuple(r[z]for r in C)for z in range(len(C[0])));J={};rows0={}
    for s in S:
        v=[];B=[]
        for y in range(len(C)):
            q=e=F(0)
            for d in D:
                c=prod(rational(L[i][s[i],d[i]])for i in range(len(A)))
                q+=c*observed[(*d,y)]
                if error is not None:
                    r=error[(*d,y)]if isinstance(error,dict)else error;assert r>=0;e+=abs(c)*r
            v.append(q);B.append((max(F(0),q-e),min(F(1),q+e)))
        J[s]=tuple(v)
        if error is not None:
            if any(a>b for a,b in B):rows0[s]=dict(status='inconsistent projected intervals');continue
            K=tuple(i for i,c in enumerate(cols)if row_feasible(B,tuple((x,x)for x in c))is not None)
            lo=sum(a for a,b in B);hi=min(F(1),sum(b for a,b in B))
            rows0[s]=dict(status='incompatible row'if not K else'identified'if lo>0 and len(K)==1 else'unresolved',
                           support=(lo,hi),candidates=K)
    amp=prod(max(row_l1(M0))for M0 in L)
    if error is not None:return dict(status='interval row certificate',rows=rows0,amplification=amp)
    mu={s:sum(v)for s,v in J.items()}
    if any(x<0 for v in J.values()for x in v)or sum(mu.values())!=1:return dict(status='invalid recovered latent moments')
    if any(sum(J[s][y]*prod(A[i][s[i]]**d[i]for i in range(len(A)))for s in S)!=p for (*d,y),p in observed.items()):
        return dict(status='moment replay mismatch')
    O={};U=[]
    for s,v in J.items():
        if not mu[s]:U.append(s);continue
        b=tuple(x/mu[s]for x in v);K=[i for i,c in enumerate(cols)if c==b]
        if not K:return dict(status='no deterministic result state',tuple=s)
        if len(K)>1:U.append(s)
        else:O[s]=K[0]
    return dict(status='identified supported separated rows',operation=O,unidentified=tuple(U),mu=mu,
                moment_features=len(D)*len(C),amplification=amp)

def sufficient_error(expectations,result,support_lower):
    """Simple uniform per-moment absolute error sufficient for row nearest-column
    identification with exact calibration; actual rectangular cert often tighter.
    Caller must justify support lower and sample error; no probability invented."""
    A=tuple(tuple(map(F,a))for a in expectations);C=tuple(tuple(map(F,r))for r in result);u=F(support_lower)
    assert 0<u<=1 and probability_columns(M(C))
    cols=tuple(tuple(r[j]for r in C)for j in range(len(C[0])))
    if len(cols)<2:return None
    d=min(sum(abs(a-b)for a,b in zip(x,y))/2 for i,x in enumerate(cols)for y in cols[i+1:])
    amp=prod(max(row_l1(V(a).inv()))for a in A)
    # Any two proper scaled columns μ c, μ' d have l1 separation at least μ TV(c,d)
    # (triangle and mass difference). Two candidate rows each within E of projection
    # require 2E>=that gap; strict E<support_min*d/2 excludes alternatives.
    return dict(error_strictly_below=u*d/(2*len(C)*amp),min_result_TV=d,amplification=amp,moment_count=prod(map(len,A))*len(C))

def selftest():
    # Three latent state laws in binary raw observation categories, rank2.
    C=((F(1,5),F(1,2),F(4,5)),(F(4,5),F(1,2),F(1,5)));p=(F(1,4),F(1,2),F(1,4))
    R=separation(C);assert R['status']=='separating';f=R['f'];a=R['expectations']
    m,B=moments_from(C,p,f,degree=5);Z=recover(m,B,f,3);assert Z['rank']==3
    assert set(zip(a,p,zip(*C)))==set(zip(Z['a'],Z['pi'],zip(*Z['channel'])))
    # Calibrated unknown operation, two distinct persisted handles (may each serve multiple slots).
    S=tuple(product(range(3),repeat=2));mu={s:F(1,8)for s in S if s!=(1,2)}
    op={s:(s[0]*2+s[1])%3 for s in mu} # arbitrary fixture truth table, not supplied learner
    O=op_moment_observations((a,a),C,mu,op);P=operation_from_moments((a,a),C,O)
    assert P['operation']==op and P['unidentified']==((1,2),)
    W=V(a).inv();lo=conditioning_lower(C);assert all(x>=y for x,y in zip(row_l1(W),lo))
    for i,x in enumerate(a):assert row_l1(W)[i]==prod((1+y)/abs(x-y)for j,y in enumerate(a)if j!=i)
    e=sufficient_error((a,a),C,F(1,8))['error_strictly_below']
    K=operation_from_moments((a,a),C,O,e/2);assert all(K['rows'][s]['status']=='identified'and K['rows'][s]['candidates']==(j,)for s,j in op.items())
    assert K['rows'][1,2]['status']=='unresolved'
    return dict(rank=Z['rank'],single_view_rank=M(C).rank(),moments=len(m),supported_rows=len(op),unsupported=P['unidentified'],
                feature_count=P['moment_features'],inverse_amplification=str(P['amplification']),safe_error=str(e),lower_single_inverse=str(max(lo)))
if __name__=='__main__':print(selftest())
