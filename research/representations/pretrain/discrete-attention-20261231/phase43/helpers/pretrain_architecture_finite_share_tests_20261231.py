from pretrain_architecture_finite_share_20261231 import *
from itertools import product
import random,json,resource
from time import perf_counter
import pretrain_architecture_partition_share_20261231 as C

def partitions(n):
    P=[[]]
    for i in range(n):
        Q=[]
        for p in P:
            Q.append(p+[[i]])
            for j,b in enumerate(p):Q.append(p[:j]+[b+[i]]+p[j+1:])
        P=Q
    return P
def independent(M,records,tag=None):
    E=M.E;V=[]
    for a,n in records:
        v,s=row_vector(a,n,E.atoms);V.append(tuple(s*x for x in v)if v is not None else (s,)*len(E.atoms))
    z=F(0);h=F(0)
    for p in partitions(len(V)):
        v=E.eta**len(p)
        for B in p:v*=factorial(len(B)-1)*sum(w*prod(V[i][j]for i in B)for j,w in enumerate(E.weights))
        z+=v
        if tag and any(set(tag)<=set(B)for B in p):h+=v
    return z/rising(E.eta,len(V)),h/z if tag else None

rng=random.Random(311226);checks=0
for it in range(18):
    r=2+rng.randrange(3);eta=F(1+rng.randrange(5),3);atoms=[(F(j+1,r+1),1-F(j+1,r+1))for j in range(r)]
    weights=[F(1,r)]*r;M=Model(atoms,weights,eta);B=Model(atoms,weights,eta,False);z=F(1);R={};closed=[]
    for i in range(10):
        q=(i+sum(sum(n)for a,n in R.values()))%3
        if q not in R:
            w=F(rng.randrange(3),2);a=Row(tuple(F(rng.randrange(3)if w else 1+rng.randrange(3),2)for y in range(2)),w)
            R[q]=a,(0,0);M.open(q,a);B.open(q,a)
        p=M.law(q);assert p==B.law(q)
        y=rng.randrange(2);z*=p[y];M.observe(q,y);B.observe(q,y)
        a,n=R[q];v=list(n);v[y]+=1;R[q]=(a,tuple(v));assert M.evidence()==z;checks+=1
        if i in (3,7):q=min(R);closed.append(R.pop(q));M.close(q);B.close(q)
    truth,same=independent(M,closed+list(R.values()),(len(closed),len(closed)+1)if len(R)>1 else None);assert truth==z;checks+=1
    K=hk(M.H);alpha=M.E.alpha
    V=[integrate(K,alpha,mode=a)for a in ('atom','type','rank')];assert all(v['status']=='exact'and v['value']==V[0]['value']for v in V);checks+=1
    if len(R)>1:q,r=list(R)[:2];assert same==M.same_table(q,r);checks+=1
    Q=unpack(pack(M));assert Q.H==M.H and Q.rows==M.rows and Q.evidence()==z;checks+=1
    if R:
        q=next(iter(R));p=M.law(q);N=unpack(pack(M));Q=N.law_bounds(q,dict(max_coefficients=0),(F(1,2),F(1,2)))
        assert all(l<=v<=u for v,(l,u)in zip(p,Q['intervals'])) and sum(Q['approximation'])==1 and sum(abs(a-b)for a,b in zip(p,Q['approximation']))/2<=Q['TV_upper'];checks+=1
# Proper exact zeros and constant finite-likelihood type.
B=Model(((1,0),(0,1)),(F(1,2),F(1,2)),1);r=Row((F(0),F(0)),F(1));B.open(0,r);assert B.law(0)==(F(1,2),F(1,2));B.observe(0,1);assert B.law(0)==(F(0),F(1));checks+=1
r=Row((F(1),F(1)),F(1));T,s=row_vector(r,(1,1),((F(1,4),F(3,4)),(F(3,4),F(1,4))));assert T is None;checks+=1
# Rational interior cubature exactly matches uniform Dir binary moments
# through degree3: nodes1/6,1/2,5/6 weights3/8,1/4,3/8. Test whole raw
# laws under endogenous fresh/no fresh route, not just moments.
A=((F(1,6),F(5,6)),(F(1,2),F(1,2)),(F(5,6),F(1,6)));W=(F(3,8),F(1,4),F(3,8))
r=Row((F(1,2),F(1,2)),F(2));eta=F(3,2)
for raw in product(range(2),repeat=3):
    X=Model(A,W,eta);Y=C.Model((F(1),F(1)),eta);q=0;X.open(q,r);Y.open(q,r)
    for i,y in enumerate(raw):
        assert X.law(q)==Y.law(q);X.observe(q,y);Y.observe(q,y);assert X.evidence()==Y.evidence()
        if y==1 and i<2:q+=1;X.open(q,r);Y.open(q,r)
        for k in range(q):assert X.same_table(k,q)==Y.same_cluster(k,q)
        checks+=1
# Main tractability fixture: all 12 actual row likelihood types distinct
# because local base varies, one observed byte each, but evaluated
# likelihood vectors span {1,atom_y} rank2; 8 parent atoms.
r=8;A=tuple((F(j+1,r+1),1-F(j+1,r+1))for j in range(r));W=(F(1,r),)*r;M=Model(A,W,F(2),False)
for j in range(12):M.replace(j,Row((F(j+1,7),F(2,7)),F(1)),(1,0))
K=hk(M.H);alpha=M.E.alpha
assert len(K)==12;tests={}
for mode in ('auto','atom'):
    t=perf_counter();Q=integrate(K,alpha,mode=mode);tt=perf_counter()-t;tests[mode]=dict(seconds=tt,mode=Q['mode'],rank=Q['rank'],stats=Q['stats'],plans=Q['plans'],value=Q['value'])
assert tests['auto']['mode']=='rank'and tests['auto']['rank']==2 and tests['auto']['value']==tests['atom']['value']
for x in tests.values():del x['value']
b=len(pack(M))
for j in range(1,12):M.close(j)
b2=len(pack(M));N=unpack(pack(M));assert M.law(0)==N.law(0)
print(json.dumps(dict(controls=checks,benchmark=dict(rows=12,distinct_types=len(K),parent_atoms=r,observations=12,
    exact_routes=tests,all_equal=True,full_active_wire_bytes=b,one_active_closed_wire_bytes=b2,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    source='constructed only'))),flush=True)
