import random,json,math,resource
from time import perf_counter
from itertools import product
from collections import defaultdict,Counter
from fractions import Fraction as F
from pretrain_architecture_hierarchical_count_20261231 import *

def direct(alpha,A,records,moment=None):
    # Independent multivariate expansion of full raw factor product,
    # not transformed univariate moment code.
    polys={g:{(0,)*A:F(1)}for g in alpha};s=F(1)
    for a,n in records:
        den=a.kappa
        for k in range(sum(n)):s/=den+k
        for y,c in enumerate(n):
            for j in range(c):
                if not a.share:s*=a.beta[y]+j;continue
                D=defaultdict(F)
                for e,v in polys[a.group].items():
                    b=a.beta[y]+j
                    if b:D[e]+=v*b
                    ee=list(e);ee[y]+=1;D[tuple(ee)]+=v*a.share
                polys[a.group]=D
    for g,P in polys.items():
        s0=F(0);a=alpha[g];a0=sum(a)
        for m,v in P.items():
            if moment and moment[0]==g:m=tuple(x+y for x,y in zip(m,moment[1]))
            for x,i in zip(a,m):
                for j in range(i):v*=x+j
            for j in range(sum(m)):v/=a0+j
            s0+=v
        s*=s0
    return s

def fullbuild(alpha,A,records):
    roots={g:[Counter()for _ in range(A)]for g in alpha};scalar=F(1);D={}
    for q,(a,n) in records.items():
        p=1/rising(a.kappa,sum(n))
        for y,c in enumerate(n):
            if a.share:
                p*=a.share**c
                for j in range(c):roots[a.group][y][(a.beta[y]+j)/a.share]+=1
            else:p*=rising(a.beta[y],c)
        scalar*=p
    M=Model(alpha,A);M.rows=dict(records);M.scale=scalar
    M.parents={g:Parent(alpha[g],tuple(R),tuple(rebuild(r)for r in R))for g,R in roots.items()}
    return M

rng=random.Random(311226);checks=0
for it in range(15):
    A=2+rng.randrange(3);G={0:tuple(F(1+rng.randrange(4),2)for y in range(A)),1:tuple(F(1+rng.randrange(4),3)for y in range(A))}
    M=Model(G,A);J=Model(G,A,False);record={};closed=[];z=F(1)
    def row():
        w=F(rng.randrange(4),2);a=tuple(F(rng.randrange(3)if w else 1+rng.randrange(3),2)for y in range(A))
        return Row(a,w,rng.randrange(2))
    for t in range(14):
        # Endogenous actual key depends only previous raw observations and
        # current live row counts; no oracle/latent parameter read.
        q=(t+sum(sum(n)for _,n in record.values()))%4
        if q not in record:
            a=row();M.open(q,a);J.open(q,a);record[q]=(a,(0,)*A)
        a,n=record[q];v=M.law(q);assert v==J.law(q) and sum(v)==1
        y=rng.randrange(A);assert M.law(q,y)==v[y]
        z*=v[y];M.observe(q,y);J.observe(q,y);nn=list(n);nn[y]+=1;record[q]=(a,tuple(nn))
        assert M.evidence()==z and M.signature()==J.signature()
        if t in (5,9,13):
            q=min(record);closed.append(record.pop(q));M.close(q);J.close(q);assert M.evidence()==z
        checks+=1
    R=closed+list(record.values())
    assert direct(G,A,R)==z;checks+=1
    for g,p in M.parents.items():
        v=p.means()
        for y in range(A):
            m=tuple(int(i==y)for i in range(A));d=direct(G,A,R,(g,m))/z
            assert v[y]==p.mean(y)==p.moment(m)==p.brute(m)[0]/p.z==d;checks+=1
        assert p.z==p.brute()[0]
        assert p.signature()==unpack_root(p.alpha,pack_root(p)).signature()
        assert p.z==arbitrary_moment(p.polys,lambda m:prod(rising(a,n)for a,n in zip(p.alpha,m))/rising(p.a0,sum(m)))
    if record:
        q=next(iter(record));a,n=record[q];N=M.clone();n2=tuple(rng.randrange(3)for _ in n);a2=row()
        N.replace(q,a2,n2);r=dict(record);r[q]=a2,n2
        assert N.evidence()==direct(G,A,closed+list(r.values()))
        assert M.evidence()==z;checks+=1
# Partition-root quotient, exact finite observable fresh probe moments.
def partitions(n,low=1):
    if n==0:yield ()
    else:
        for j in range(low,n+1):
            for p in partitions(n-j,j):yield (j,)+p
A=2;alpha=(F(1,2),F(3,2));R=Row((F(0),F(1,3)),F(2),0);SIG=set();V=set()
for p in partitions(8):
    M=Model({0:alpha},A,False)
    for j,k in enumerate(p):M.open(j,R);M.replace(j,R,(k,0));M.close(j)
    b=M.parents[0];SIG.add(b.signature());V.add(tuple(b.moment((k,0))for k in range(9)))
    wire=pack_root(b,R);u=unpack_root(alpha,wire,R);assert b.signature()==u.signature() and b.means()==u.means()
    checks+=1
assert len(SIG)==len(V)==22;checks+=1
# Same root posterior despite different per-row cross-symbol associations.
M=Model({0:alpha},2);N=Model({0:alpha},2)
for j,n in enumerate(((2,1),(1,2))):M.replace(j,R,n)
for j,n in enumerate(((2,2),(1,1))):N.replace(j,R,n)
assert M.signature()==N.signature() and M.parents[0].means()==N.parents[0].means()
assert M.law(0)!=N.law(0);checks+=1
# Atomic support with zero-valued components requires exact zero counts.
P=AtomicParent(((1,0),(0,1),(F(1,2),F(1,2))),(F(1,3),)*3)
Q=P.edit({0:{F(0):1}});assert Q.z==F(1,2) and Q.moment((1,0))==F(5,6)
Z=Q.edit({1:{F(0):1}});assert Z.moment((1,0))==F(1,2)
W=Z.edit({0:{F(0):-1},1:{F(0):-1}});assert W.z==1 and W.moment((1,0))==F(1,2)
checks+=1
# Exact synthetic update/recompute and all-parent mean compiler: one
# fixed prospective construction; output only resource quantities.
rng=random.Random(321226);A=6;G={0:tuple(F(1+y,3)for y in range(A))}
rows={}
for q in range(12):
    a=Row(tuple(F(1+rng.randrange(3),2)for _ in range(A)), F(1+rng.randrange(3),2),0)
    n=[0]*A
    for _ in range(4):n[rng.randrange(A)]+=1
    rows[q]=a,tuple(n)
t=perf_counter();M=fullbuild(G,A,rows);prep=perf_counter()-t
P=M.parents[0];s=P.storage();t=perf_counter();mean=P.means();tm=perf_counter()-t
t=perf_counter();mean2=tuple(P.mean(i)for i in range(A));tm2=perf_counter()-t;assert mean==mean2
menu=[]
for q,(a,n)in rows.items():
    n0=list(n);i=next(i for i,v in enumerate(n)if v);n0[i]-=1;n0[(i+1)%A]+=1
    menu.append((q,a,tuple(n0)))
    menu.append((q,Row(a.beta,a.share+F(1,2),0),n))
t=perf_counter();z=[];stats=Counter()
for q,a,n in menu:
    X=M.clone();X.replace(q,a,n);z.append(X.evidence());stats.update(X.stats)
tu=perf_counter()-t
t=perf_counter();z2=[]
for q,a,n in menu:
    rr=dict(rows);rr[q]=a,n;z2.append(fullbuild(G,A,rr).evidence())
tf=perf_counter()-t;assert z==z2
# Closed-only root state actual code (immutable template external).
T=Model({0:alpha},2,False);sizes=(1,1,2,2,3,4,5,6,7,8)
for q,k in enumerate(sizes):T.replace(q,R,(k,0));T.close(q)
P2=T.parents[0];w0=pack_root(P2);w1=pack_root(P2,R);assert unpack_root(alpha,w1,R).signature()==P2.signature()
print(json.dumps(dict(controls=checks,benchmark=dict(alphabet=A,rows=len(rows),events=sum(sum(n)for _,n in rows.values()),candidates=len(menu),
 preparation_seconds=prep,compiled_parent_means_seconds=tm,separate_parent_means_seconds=tm2,persistent_update_total_seconds=prep+tu,complete_rebuild_seconds=tf,
 actual_update_stats=dict(stats),all_exact=True,parent_storage=s,root_generic_bytes=len(w0),root_profile_bytes=len(w1),root_profile_events=sum(sizes),
 root_profile_storage=P2.storage(),process_peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,source='constructed, no corpus'))),flush=True)
