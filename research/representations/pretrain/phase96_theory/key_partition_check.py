from key_partition import *
from positional_state_library import Trie,fold
from itertools import product
from time import perf_counter
import json
t=perf_counter()
def forward(raw,z,W,K,p,a,b):
 n=len(raw);F0=[F(0)]*(n+1);F0[0]=O;A=F(a,a+b);B=F(b,a+b)
 for i in range(n):
  f=F0[i];F0[i+1]+=f*p[i]*(A if i and b else O)
  if not i or not b:continue
  den=sum(W[z[i]][z[j]]*min(K,i-j)for j in range(i))
  for j in range(i):
   d=min(K,i-j)
   for l in range(1,d+1):
    m=min(l,n-i)
    if raw[j:j+m]==raw[i:i+m]:
     F0[i+m]+=f*B*W[z[i]][z[j]]/den
 return F0[n]

# Same deterministic symbol path equality propagates on the actual
# raw prefix trie, with no observed hidden labels beyond seed pins.
w=b'ababababab';T=Trie((w,));n=len(w);p=(F(1,2),)*n;X=Index(w,cache_limit=n*4);K=3
F0=fold(T,((T.paths[0][0],T.paths[0][2]),),((T.paths[0][0],T.paths[0][1]),),True)
P=from_folded(T,F0,2,{F0.partition[0]:(0,)})[0]
assert P.resolved() and P.labels()==tuple(i%2 for i in range(n+1))
P0=Partition(2,range(n+1),{0:(0,),1:(1,),2:(0,)})
W=((1,5),(3,1));B=Box(W,W)
U0=bound(X,P0,B,K,p,1,1,route="range")["upper"]
U1=bound(X,P,B,K,p,1,1,route="range")["upper"]
assert P.refines(P0) and U1<U0
assert U1==forward(w,P.labels(),W,K,p,1,1)
assert U1==bound(X,P,B,K,p,1,1,route="direct")["upper"]
# All positions forced equal but no label pinned: query-local self
# tie cancels every diagonal amplitude; exact neutral uniform law.
Pc=Partition(2,(71,)*(n+1));Bc=Box(((1,1),(1,1)),((None,None),(None,None)))
C0=bound(X,Pc,Bc,K,p,1,1,route="range")["upper"]
assert C0==forward(w,(0,)*(n+1),((1,1),(1,1)),K,p,1,1)
# Heterogeneous unknown domains, repeated and singleton classes,
# explicit inequality excluding current q. Arbitrary nonconsecutive
# class IDs and multiple singletons sharing domain cohort.
w2=b'abacbaab';n2=len(w2);Y=Index(w2,cache_limit=100);p2=(F(1,3),)*n2
v=(11,7,11,23,31,41,23,51,61)
D={11:(0,1),7:(1,2),23:(0,2),31:(0,1),41:(0,1),51:(1,2),61:(0,1,2)}
P2=Partition(3,v,D,((11,23),(7,51)))
P3=Partition(3,v,D);P4=Partition(3,range(n2+1))
assert P2.refines(P3)and P3.refines(P4)
W2=((1,3,7),(2,1,4),(5,2,1));B2=Box(W2,W2)
R=[bound(Y,P0,B2,4,p2,1,1,route="range",details=True)for P0 in (P2,P3,P4)]
assert R[0]["upper"]<=R[1]["upper"]<=R[2]["upper"]
for P0,z in zip((P2,P3,P4),R):
 assert bound(Y,P0,B2,4,p2,1,1,route="direct")["upper"]==z["upper"]
 assert bound(Y,P0,B2,4,p2,1,1)["upper"]==z["upper"]
# Exhaustive actual compatible label trajectories, not necessarily
# all deterministic transition realizations; conservative superset.
C=[]
for lab in product(range(3),repeat=n2+1):
 if P2.contains(lab):
  z=forward(w2,lab,W2,4,p2,1,1);assert z<=R[0]["upper"];C.append(z)
assert C
# All actual local grouped sufficient statistics compare directly.
V=tuple(F(i+1,n2+1)for i in range(n2+1));groups_checked=0
for P0 in (P2,P3,P4):
 c=Cohorts(Y,P0);c.build()
 for i in range(1,n2):
  for K0 in (1,3,20):
   assert sorted(cg(c,i,K0,V,"range"))==sorted(cg(c,i,K0,V,"direct"));groups_checked+=1
# Codec-price floor changes paid result, not law; cap unresolved.
r=bound(Y,P2,B2,4,p2,1,1,fee_bits=8,old=max(C),route="range")
assert r["excluded"]==(r["paid_upper"]<=max(C))
M=Meter({"partition_rank_records":0});Y0=Index(w2,M)
r0=bound(Y0,P2,B2,4,p2,1,1,route="range");assert r0["status"]=="unresolved"
print(json.dumps(dict(fold_classes=F0.n,seed_upper=str(U0),forced_upper=str(U1),neutral_unpinned=str(C0),compatible_labels=len(C),actual_max=str(max(C)),domain_neq_upper=[str(r["upper"])for r in R],groups=groups_checked,group_counts=[r["partition_groups"]for r in R],paid_excluded=r["excluded"],seconds=perf_counter()-t)))
