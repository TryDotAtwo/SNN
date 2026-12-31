"""Independent controls for full rational finite-rank memory theorem,
especially bounded rational rotation and canceled bad latent modes.
No natural raw data or fitting."""
from fractions import Fraction as F
from random import Random
from collections import defaultdict
from time import perf_counter
from itertools import product
import hashlib,json
import pretrain_native_rational_relative_20261231 as C
import pretrain_native_rational_relative_deploy_20261231 as D
import pretrain_native_relative_kernel_20261231 as I

def fmt(x):
    if isinstance(x,F):return dict(numerator=x.numerator,denominator=x.denominator)
    if isinstance(x,dict):return {k:fmt(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [fmt(v) for v in x]
    return x
def values(M,q,k,T):
    v=dict(M.U[k]);out=[]
    for _ in range(T):
        out.append(sum((x*v.get(i,F(0)) for i,x in M.R[q]),F(0)));z=defaultdict(F)
        for i,w in v.items():
            for j,x in M.P[i]:z[j]+=w*x
        v={i:x for i,x in z.items() if x}
    return tuple(out)
def companion_realization(p,v,prior=((1,1),)):
    r=len(p)-1;P=[]
    for i,a in enumerate(p[:-1]):
        x=[]
        if i:x.append((i-1,1))
        if a:x.append((r-1,-a))
        P.append(tuple(x))
    return C.Realization(tuple(P),(tuple((i,x) for i,x in enumerate(v) if x),),(((0,1),),),prior,nonnegative_contract=True)
def padic_e(x,p):
    if not x:return None
    a,b=abs(x.numerator),x.denominator;v=0
    while a%p==0:a//=p;v-=1
    while b%p==0:b//=p;v+=1
    return v # log_p norm
def records(w,p):
    a=None;V=[]
    for i,x in enumerate(w):
        z=padic_e(x,p)
        if z is not None and (a is None or z>a):V.append((i,x,z));a=z
    return tuple(V)
rng=Random(609172);ct=defaultdict(int);start=perf_counter();results={}
def check(name,M,expected,p0=None,H=20):
    t=perf_counter();A=C.Analysis(M);assert A.g['memory']==expected
    if p0 is not None:assert A.p==tuple(map(F,p0))
    K=D.Kernel.from_analysis(A);wire=D.pack(K);K2=D.unpack(wire);assert K2.p==A.p and K2.initial==K.initial and K2.prior==K.prior and K2.minimal()==A.p
    for q in range(M.Q):
        for k in range(M.K):
            V=values(M,q,k,3*M.n+9);assert K.values(q,k,len(V))==V;ct['independent_recurrence_terms']+=len(V)
    G=D.History(K,H);o,plan=D.plan(A,H,queries=H)
    P=D.Companion(K,H,classification=A.g) if expected in ('constant','logarithmic') else None;hist=[]
    for i in range(H):
        e=(None,None) if not rng.randrange(5) else (rng.randrange(M.K),rng.randrange(M.A));hist.append(e)
        for z in (G,o)+((P,) if P is not None else ()):z.step(*e)
        q=rng.randrange(M.Q);x=G.law(q);assert o.law(q)==x and sum(x,F(0))==1
        if P is not None:assert P.law(q)==x
        # Independent direct original rational graph lag weights.
        V=[values(M,q,k,i+1) for k in range(M.K)];a=list(M.prior[q])
        for j,(k,y) in enumerate(reversed(hist)):
            if k is not None:a[y]+=V[k][j]
        z=sum(a,F(0));assert tuple(v/z for v in a)==x;ct['exact_probability_controls']+=1
    Z=D.History.restore(K,G.snapshot());assert all(Z.law(q)==G.law(q) for q in range(M.Q));ct['history_state_roundtrip']+=1
    if P is not None:
        A1=D.Companion.restore(K,P.snapshot(),classification=A.g);assert all(A1.law(q)==P.law(q) for q in range(M.Q))
        S=D.Companion(K,0,classification=A.g,grow=True)
        for e in [(None,None)]*3+hist:S.step(*e)
        assert all(S.law(q)==P.law(q) for q in range(M.Q));ct['exact_shift_grow_companion']+=M.Q
    results[name]=dict(analysis=A.report(),model_wire_bytes=len(wire),plan=plan,selected=o.report(),history=G.report(),
                       companion=None if P is None else P.report(),seconds=perf_counter()-t)
    ct['cases']+=1;return A,K
# Rank-one true decay: bounded real weights, bad p-adic place.
M=C.Realization((((0,F(1,2)),),),(((0,1),),),(((0,1),),),((1,1),))
A,K=check('decay',M,'linear',(-F(1,2),1));assert A.g['place']=='nonarchimedean';w=K.values(0,0,16);V=records(w,2);assert len(V)==16
# Bounded rational rotation analogue: exact Euclidean rotation with
# cos=3/5, sin=4/5 preserves norm, K=2+cos(d theta) in [1,3].
M=C.Realization((((0,1),),((1,F(3,5)),(2,F(4,5))),((1,F(-4,5)),(2,F(3,5)))),
                (((0,2),(1,1)),),(((0,1),(1,1)),),((1,1),),nonnegative_contract=True)
A,K=check('bounded_rational_rotation',M,'linear',(-1,F(11,5),F(-11,5),1));assert A.g['place']=='nonarchimedean'
w=K.values(0,0,24);assert all(1<=v<=3 for v in w);V=records(w,5);W=tuple(x for d,x,e in V[:12])
ss={F(0)}
for x in W:
    previous=len(ss);ss|={a+x for a in ss};assert len(ss)==2*previous
results['bounded_rational_rotation'].update(finite_record_count=len(V),record_exponents=tuple(e for d,x,e in V),checked_distinct_subsets=len(ss),real_value_range=(min(w),max(w)))
ct['padic_subset_controls']=len(ss)
# Positive rational operator with rational edge entries but good
# observable recurrence (cycle total multiplier1); raw matrix entries
# alone are NOT the classification.
M=C.Realization((((1,2),),((0,F(1,2)),)),(((0,F(1,3)),),),(((0,1),(1,1)),),((F(1,7),F(2,7)),))
check('rational_unit_cycle',M,'logarithmic',(-1,0,1),H=31)
# Good signed recurrence with repeated unit eigenvalue and oscillation.
# K_d=(d+1)^2+(-1)^d/2 >= 1/2, no positivity inferred from sample.
p=(-1,2,0,-2,1);V=tuple(F((d+1)**2)+F((-1)**d,2) for d in range(4))
M=companion_realization(p,V,((F(1,5),F(2,5)),));A,K=check('signed_polynomial_oscillator',M,'logarithmic',p,H=64)
assert A.g['cyclotomic']==((1,3),(2,1))
# Hidden expanding/decaying rational mode cancellation, finite support.
M=C.Realization((((0,F(1,2)),),((1,F(1,2)),),()),(((0,1),(1,1),(2,F(3,2))),),
                (((0,1),(1,-1),(2,1)),),((1,1),),nonnegative_contract=True)
check('canceled_bad_latent_modes',M,'constant',(0,1))
# Archimedean expansion with integral noncyclotomic observable p.
M=companion_realization((-1,-1,1),(1,1));A,K=check('fibonacci_growth',M,'linear',(-1,-1,1));assert A.g['place']=='archimedean'
# Zero kernel and prior-only state.
M=C.Realization((),((),),((),),((1,2),));check('zero_kernel',M,'constant',(1,))
# Random actual nonnegative rational graphs, multi-key/query: known
# finite bound, exact common recurrence through original P comparisons.
for j in range(4):
    n=rng.randrange(1,5);P=tuple(tuple((i,F(rng.randrange(1,4),rng.randrange(1,4))) for i in range(n) if rng.randrange(2)) for s in range(n))
    U=tuple(tuple((i,F(rng.randrange(1,3),rng.randrange(1,4))) for i in range(n) if rng.randrange(2)) for k in range(2))
    R=tuple(tuple((i,F(rng.randrange(1,3),rng.randrange(1,4))) for i in range(n) if rng.randrange(2)) for q in range(2))
    M=C.Realization(P,U,R,((1,1),(2,1)));T=C.Analysis(M);K=D.Kernel.from_analysis(T);assert K.minimal()==T.p
    for q in range(2):
        for k in range(2):assert K.values(q,k,4*n+4)==values(M,q,k,4*n+4);ct['multi_pair_recurrence_terms']+=4*n+4
# Classifier exact cyclotomic scan bound and unknown fallback. A known
# period factor cannot be identified under cap0, but exact history safe.
p=(-1,2,0,-2,1);M=companion_realization(p,tuple(F((d+1)**2)+F((-1)**d,2) for d in range(4)))
T=C.Analysis(M,max_order_scan=0);assert T.g['memory']=='unknown';o,g=D.plan(T,10);assert g['chosen']=='history'
ct['unknown_class_fallback']=1
# Good certificate tampering rejected; polynomial factors actual.
try:D.Good(D.Kernel.from_analysis(C.Analysis(M)),{'memory':'logarithmic','zero_multiplicity':0,'cyclotomic':((1,4),)})
except ValueError:ct['bad_class_certificate_rejected']=1
else:raise AssertionError('wrong factor certificate')
print(json.dumps(fmt(dict(controls=dict(ct),cases=results,total_seconds=perf_counter()-start))),flush=True)
