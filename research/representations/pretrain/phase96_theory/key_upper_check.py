from key_upper import *
from itertools import product
from time import perf_counter
import json
t0=perf_counter();checks=0
raw=bytes((0,1,0,2,1,0,1,2,0,1,0,2,2,1));X=Index(raw,cache_limit=len(raw)**2)
# Actual suffix ordering, LCP and rank rectangle parity for all
# queried lengths on this single constructed tape.
assert X.sa==tuple(sorted(range(len(raw)),key=lambda p:raw[p:]))
for i in range(len(raw)):
 for j in range(len(raw)):
  k=0
  while i+k<len(raw)and j+k<len(raw)and raw[i+k]==raw[j+k]:k+=1
  assert X.lcp(i,j)==k;checks+=1
 for l in range(1,len(raw)-i+1):
  a,b=X.group(i,l);assert set(X.sa[a:b])=={p for p in range(len(raw))if raw[p:p+l]==raw[i:i+l]}
  for lo in (0,3):
   for hi in (5,len(raw)-1):
    assert X.count(a,b,lo,hi)==sum(lo<=p<=hi and raw[p:p+l]==raw[i:i+l]for p in range(len(raw)));checks+=1
    S=[p for p in range(lo,hi+1)if raw[p:p+l]==raw[i:i+l]]
    assert X.extreme(a,b,lo,hi)==max(S,default=None)and X.extreme(a,b,lo,hi,False)==min(S,default=None)
# Every labeled-prefix size / actual launch group against exact
# all-donor direct reference for arbitrary positive suffix values.
labels=tuple((i%3)for i in range(len(raw)+1));L=Labels(X,3);V=tuple(F(i+1,len(raw)+1)for i in range(len(raw)+1));groupchecks=0
for u0 in range(len(raw)+1):
 for i in range(1,len(raw)):
  for K in (2,5,20):
   A,B,H=groups(X,L,i,K,V);C,D,J=direct_groups(X,L,i,K,V)
   assert A==C and sorted(B)==sorted(D)and dict(H)==dict(J);groupchecks+=1
   assert singleton_max(X,i,K,V,u0)==max((c/h for h,c in B),default=Z)
 if u0<len(raw):L.append(labels[u0])
for i in range(len(raw)):assert L.pop()==labels[len(raw)-1-i]
assert not L.v and L.live==0 and not L.F
# Local box fractional max exactly finite vertex envelope; no
# approximate sort/continuous optimizer claim for physical ticket menu.
G=((2,1,1,3),(5,F(4,3),2,8),(3,F(5,2),1,2))
z=max(sum(F(w)*F(c)for w,(h,c,a,b)in zip(v,G))/sum(F(w)*h for w,(h,c,a,b)in zip(v,G))for v in product(*((a,b)for h,c,a,b in G)))
assert fractional(G)==z
assert fractional(((1,F(1,3),1,None),(2,O,1,3)))==F(10,21)
# Independent actual raw prefix forward sum enumerating legal intervals
# (complete and strict final censor) for any fully assigned key tape.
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
# Exact fully assigned actual arbitrary positive directed weights.
W=((F(1),F(3),F(2)),(F(5),F(1),F(4)),(F(1),F(2),F(6)));box=Box(W,W);p=tuple(F(1,4)for c in raw)
A=Labels(X,3,labels);r=upper(X,A,box,4,p,15,1,route="range")
assert r["status"]=="exact_replay"and r["upper"]==forward(raw,labels,W,4,p,15,1)
assert upper(X,A,box,4,p,15,1,route="direct")["upper"]==r["upper"]
# Actual partial prefix relaxation checked over all completions of
# a small label/row menu; exact raw full objective, not Jensen score.
w=bytes((0,1,0,1,0,0));K=3;Q=2;P=(F(1,2),)*len(w);Y=Index(w,cache_limit=100)
lo=((1,1),(1,1));hi=((4,4),(4,4));B=Box(lo,hi);L0=Labels(Y,Q)
actual={}
for lab in product(range(Q),repeat=len(w)):
 for t in product((1,4),repeat=4):
  W0=(t[:2],t[2:]);v=forward(w,lab,W0,K,P,1,1);actual[lab,t]=v
maximum=max(actual.values());U0=upper(Y,L0,B,K,P,1,1,route="range")["upper"];assert U0>=maximum
chosen=(0,1,0,1,0,0);us=[U0]
for j,q in enumerate(chosen):
 same0=unchanged_on_append(L0,B,q);L0.append(q)
 u1=upper(Y,L0,B,K,P,1,1,route="range")["upper"];assert u1<=us[-1]
 if same0:assert u1==us[-1]
 assert u1>=max(v for (lab,t),v in actual.items()if lab[:j+1]==chosen[:j+1]);us.append(u1)
for j in range(len(chosen)):L0.pop()
# All donors same causal key is the genuine neutral topology:
# normalized row weight cancels, exact uniform raw law. It can
# substantially tighten an unconstrained donor relaxation.
LC=Labels(Y,Q,(0,)*len(w));UC=upper(Y,LC,B,K,P,1,1,route="range")["upper"]
assert UC==forward(w,(0,)*len(w),((1,1),(1,1)),K,P,1,1) and UC<U0
assert upper(Y,L0,B,K,P,1,1,route="range")["upper"]==U0
# Query-row asymmetric box; partial upper stronger when q assigned,
# optional supplied actual query-set still safe for matching completions.
B2=Box(((1,2),(3,1)),((2,4),(5,2)));L2=Labels(Y,Q,(0,1,0))
U2=upper(Y,L2,B2,K,P,1,1,route="range",query_sets={3:(1,),4:(0,),5:(0,)})["upper"]
for t in product(*((a,b)for A,C in zip(B2.lo,B2.hi)for a,b in zip(A,C))):
 assert forward(w,chosen,(t[:2],t[2:]),K,P,1,1)<=U2
# Actual whole paid prune threshold from positive old reserve/full law.
old=forward(w,chosen,((1,1),(1,1)),K,P,1,1)
R=upper(Y,L2,B2,K,P,1,1,fee_bits=8,old=old,route="range")
assert R["excluded"]==(R["paid_upper"]<=old)
# Source group counts for longer constructed prefix, no corpus. Range
# prep reused across all candidates, named not wall/limb bound.
import random
rng=random.Random(20261231);z=bytes(rng.randrange(8)for _ in range(256));M=Meter();I=Index(z,M,cache_limit=len(z)*16)
K0=16;L1=Labels(I,2);B0=Box(((1,1),(1,1)),((None,None),(None,None)))
U=upper(I,L1,B0,K0,(F(1,8),)*len(z),15,1,route="range",details=True,use_singleton=False)
assert U["status"]=="certified_upper"
assert max(b for i,a,b,v in U["trace"])<=2*K0+1
M1=Meter();I1=Index(z,M1,cache_limit=len(z)*16);L11=Labels(I1,2)
U1=upper(I1,L11,B0,K0,(F(1,8),)*len(z),15,1,route="range")
assert U1["upper"]==U["upper"]
for b0 in (B0,Box(((1,1),(1,2)),((None,None),(7,3)))):
 for z0 in range(len(w)+1):
  l0=Labels(Y,2,chosen[:z0]);y0=upper(Y,l0,b0,K,P,1,1,route="range")
  y1=upper(Y,l0,b0,K,P,1,1,route="direct",use_singleton=False)
  assert y0["upper"]==y1["upper"]
# Named cap refusal returns valid trivial upper1, not a fake exclusion.
C0=Index(w,Meter({"raw_bound_launches":0}));L3=Labels(C0,2)
C1=upper(C0,L3,B,K,P,1,1,route="range");assert C1["status"]=="unresolved"and C1["upper"]==1
print(json.dumps(dict(suffix_checks=checks,group_checks=groupchecks,finite_menu=len(actual),root_upper=str(U0),actual_menu_max=str(maximum),partial_final_upper=str(us[-1]),constant_key_upper=str(UC),partial_monotone=[str(x)for x in us],full_exact=str(r["upper"]),paid_excluded=R["excluded"],long_unknown_maxgroups=max(b for i,a,b,v in U["trace"]),long_named_counts=dict(M.count),shortcut_named_counts=dict(M1.count),actual_pairs_avoided=len(z)*(len(z)-1)//2,seconds=perf_counter()-t0)))
