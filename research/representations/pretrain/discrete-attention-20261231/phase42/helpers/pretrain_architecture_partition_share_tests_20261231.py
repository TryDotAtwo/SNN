from pretrain_architecture_partition_share_20261231 import *
from time import perf_counter
import random,json,resource
from functools import lru_cache
def labelled(E,types):
    n=len(types);cache={};edges=0
    def f(mask):
        nonlocal edges
        if not mask:return F(1)
        if mask in cache:return cache[mask]
        tag=mask&-mask;rest=mask^tag;u=rest;z=F(0)
        while True:
            b=u|tag;k=b.bit_count();T=histkey(Counter(types[j]for j in range(n)if b>>j&1))
            z+=E.eta*factorial(k-1)*E.cluster_exact(T)*f(mask^b);edges+=1
            if not u:break
            u=(u-1)&rest
        cache[mask]=z;return z
    return f((1<<n)-1)/E.prior(n),len(cache),edges

def partitions(n):
    P=[[]]
    for x in range(n):
        Q=[]
        for p in P:
            Q.append(p+[[x]])
            for j,b in enumerate(p):Q.append(p[:j]+[b+[x]]+p[j+1:])
        P=Q
    return P
def explicit(E,T,tag=None):
    z=F(0);h=F(0);n=len(T)
    for p in partitions(n):
        w=E.eta**len(p)*prod(factorial(len(b)-1)*E.cluster_exact(histkey(Counter(T[j]for j in b)))for b in p)
        z+=w
        if tag and any(set(tag)<=set(b)for b in p):h+=w
    return (z/E.prior(n),h/z if tag else None)

rng=random.Random(321226);checks=0
for it in range(14):
    A=2+rng.randrange(2);alpha=tuple(F(1+rng.randrange(3),2)for y in range(A));eta=F(1+rng.randrange(4),2)
    M=Model(alpha,eta);P=Model(alpha,eta,False);closed=[];R={};z=F(1)
    def row():
        w=F(rng.randrange(3),2);return Row(tuple(F(rng.randrange(3)if w else 1+rng.randrange(3),2)for y in range(A)),w)
    for t in range(10):
        q=(t+sum(sum(n)for a,n in R.values()))%3
        if q not in R:a=row();M.open(q,a);P.open(q,a);R[q]=(a,(0,)*A)
        L=M.law(q);assert L==P.law(q);y=rng.randrange(A);z*=L[y];M.observe(q,y);P.observe(q,y)
        a,n=R[q];u=list(n);u[y]+=1;R[q]=a,tuple(u)
        assert M.evidence()==z and M.H==P.H;checks+=1
        if t in (3,7):a=min(R);closed.append(R.pop(a));M.close(a);P.close(a)
    records=closed+list(R.values());types=[row_type(a,n)[0]for a,n in records];scalar=prod(row_type(a,n)[1]for a,n in records)
    S,Q=explicit(Engine(alpha,eta),types,(len(closed),len(closed)+1)if len(R)>1 else None)
    assert scalar*S==M.evidence();checks+=1
    if len(R)>1:u,v=list(R)[:2];assert M.same_cluster(u,v)==Q;checks+=1
    b=pack(M);N=unpack(b);assert N.H==M.H and N.rows==M.rows and N.evidence()==M.evidence();checks+=1
    if R:
        q=next(iter(R));true=M.law(q)
        for cap in (0,3,10):
            E=Model(alpha,eta,False,cache_entries=0);E.H=Counter(M.H);E.rows=dict(M.rows)
            B=E.law_bounds(q,dict(max_states=cap,max_edges=cap*3,max_degree=cap),(F(1,A),)*A)
            assert all(l<=p<=u for (l,u),p in zip(B['intervals'],true))
            assert sum(B['approximation'])==1 and sum(abs(p-q)for p,q in zip(true,B['approximation']))/2<=B['TV_upper'];checks+=1
        r=next(iter(R));a,n=R[r];U=M.clone();n2=tuple(rng.randrange(3)for _ in n);a2=row();U.replace(r,a2,n2)
        T=dict(R);T[r]=a2,n2;records=closed+list(T.values());types=[row_type(a,n)[0]for a,n in records];scalar=prod(row_type(a,n)[1]for a,n in records)
        assert U.evidence()==scalar*explicit(Engine(alpha,eta),types)[0] and M.evidence()==z;checks+=1
# Posterior transition of new uninformative row has exactly no evidence
# effect; co-membership with two uninformative tags has prior 1/(1+eta).
alpha=(F(1),F(1));eta=F(3,2);A=Row((F(0),F(0)),F(2))
M=Model(alpha,eta);M.open(0,A);M.open(1,A);assert not M.H and M.evidence()==1 and M.same_cluster(0,1)==1/(1+eta)
M.observe(0,0);assert M.same_cluster(0,1)==1/(1+eta);checks+=1
# One synthetic repeated-type menu. Type multiplicity representation
# compared to exact labelled-subset DP, both cache same cluster integrals
# independently and count all work. No source.
alpha=(F(1,2),F(3,2));eta=F(3,2);R=Row((F(1,2),F(1,2)),F(2));types=[row_type(R,n)[0]for n in ((2,0),(0,2),(1,1))];T=[t for t in types for _ in range(4)];K=histkey(Counter(T))
E=Engine(alpha,eta);t=perf_counter();z=E.exact(K);t1=perf_counter()-t
E2=Engine(alpha,eta);t=perf_counter();zz,states,edges=labelled(E2,T);t2=perf_counter()-t
assert z==zz
S=Engine(alpha,eta,cache_entries=0);(l,u),lim=S.bounds(K,dict(max_states=10,max_edges=100,max_degree=12));assert l<=z<=u
M=Model(alpha,eta,False)
for j,n in enumerate(((2,0),)*4+((0,2),)*4+((1,1),)*4):M.replace(j,R,n)
before=len(pack(M));M.close(11)
for j in range(1,11):M.close(j)
after=len(pack(M));assert unpack(pack(M)).H==M.H
p_same=E.same_cluster(K,types[0],types[0]);p_different=E.same_cluster(K,types[0],types[1])
U=Model((F(1),F(1)),F(1));V=Model((F(1),F(1)),F(1));r=Row((F(0),F(0)),F(2))
for j,n in enumerate(((3,1),(1,2))):U.replace(j,r,n);U.close(j)
for j,n in enumerate(((3,2),(1,1))):V.replace(j,r,n);V.close(j)
for X in (U,V):X.open(10,r)
assert U.E.all_share(histkey(U.H))==V.E.all_share(histkey(V.H))==F(27,560) and U.law(10)[0]==F(14153,27600) and V.law(10)[0]==F(454,885);checks+=1
print(json.dumps(dict(controls=checks,benchmark=dict(rows=len(T),distinct_types=len(types),observed_events=24,
    multiplicity_seconds=t1,labelled_seconds=t2,actual_multiplicity_stats=dict(E.stats),labelled_DP_states=states,labelled_block_edges=edges,
    multiplicity_initial_states_bound=prod(n+1 for _,n in K),labelled_states_bound=2**len(T),
    bounded_stats=lim,bound_lower_positive=l>0,bound_contains_exact=True,
    full_active_wire_bytes=before,one_active_eleven_closed_wire_bytes=after,exact_same_cluster=float(p_same),exact_different_cluster=float(p_different),
    prior_same_cluster=float(1/(1+eta)),all_exact=True,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,source='constructed only'))),flush=True)
