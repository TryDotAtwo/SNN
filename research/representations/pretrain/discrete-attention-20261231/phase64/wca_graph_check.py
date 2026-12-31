"""One constructed WCA graph quotient/native all-use + NSL1 control.
No corpus. Depth k reaches exponential path count without word expansion;
independent integer layered reference and tiny explicit rational path check.
"""
from wca_graph_cache import GraphCache,Query,Budget,reference_laws,NativeRefusal
from wca_graph_native import WCA,LaunchPlan,point_value
from random import Random
from collections import Counter,defaultdict
from fractions import Fraction as F
from binary_composition_learning import Model,normalize
from weighted_composition_chart import Weighted,WeightedRules,slow
from time import perf_counter
import struct,sys,json,resource

def graph(n,width,seed,ren=0,dup=1):
 r=Random(seed);V=[[(ren,i,j)for j in range(width if i not in (0,n)else 1)]for i in range(n+1)]
 E=[]
 for i in range(n):
  for j,u in enumerate(V[i]):
   for k,v in enumerate(V[i+1]):
    a=r.randrange(-1,5);E.extend((u,v,a)for _ in range(dup if i==n//2 else 1))
 return Query(tuple(E),V[0][0],V[-1][0])
def explicit(W,q):
 # Only tiny first graph, independent literal word + bracket expansion.
 e,s,t=q;G=defaultdict(list)
 for u,v,a in e:G[u].append((v,a))
 def go(v,w):
  if v==t:yield w
  else:
   for u,a in G[v]:yield from go(u,w+(a,))
 Z=[F(0)]*len(W.model.symbols)
 for w in go(s,()):
  for y,p in enumerate(slow(W,w)):Z[y]+=p
 return normalize(Z)
def in_interval(x,z):
 assert point_value(z[0])<=x<=point_value(z[1]),(x,z)
def scan(ns):
 n=struct.unpack_from('<Q',ns,4)[0];i=12;out=[]
 for _ in range(n):
  p,k=struct.unpack_from('<QI',ns,i);i+=12;D={}
  for j in range(k):
   l,c,a,b,d,e=struct.unpack_from('<IBQqQq',ns,i);i+=37;D[l,c]=((a,b),(d,e))
  out.append((p,D))
 assert i==len(ns);return out

T=perf_counter();C=4;S=tuple(bytes([j+97])for j in range(C));B=normalize([2,3,4,5])
M=Model(S,B,{(0,1):(0,3,(2,3)),(1,0):(1,3,(1,2,3,2))})
W=Weighted(M,{(0,1):2,(1,0):-2,(2,3):1});W2=Weighted(Model(S,B,{**M.rows,(2,1):(0,3,(1,4))}),{(0,1):-1,(1,0):-2,(2,3):1})
# Shared suffix states under renaming and common edge multiplicity.
Q=[graph(5,3,12,0),graph(5,3,12,1,3),graph(10,3,17,2),graph(14,3,21,3),Query((),0,1),Query(((0,1,2),(0,1,-4)),0,1)]
Q.append(Q[0]);cache=GraphCache(Q,C);assert cache.roots[0]==cache.roots[1]==cache.roots[-1]
# Causal matching events: exact class subset, mixture, active no match,
# strict censor and complete at same terminal observed length.
D1={(1,0):(0,1),(2,0):(2,)};D2={(1,0):(1,),(2,0):(0,3)}
A=[(0,[(0,F(1,3),D1),(1,F(2,3),D2)]),(3,[(2,1,{})]),(7,[(3,1,{(2,1):(0,),(2,0):(2,3)})]),(8,[(4,1,{(1,0):(0,2)})])]
P=LaunchPlan(cache,A,9);N=WCA(sys.argv[1]if len(sys.argv)>1 else './libwca_graph.so',cache,W,k=3,lo=-2,hi=2,memory=64<<20)
checks=0;runs=[];refs=[];launch=[];maps=[]
for j,M1 in enumerate((W,W2,W,W2)):
 cand=j>0;runs.append(N.run(M1,candidate=cand))
 t=perf_counter();R=WeightedRules(M1);E=[]
 for q in Q:
  a,info=R.law(*q);E.append(B if a is None else a)
 refs.append(perf_counter()-t);E=tuple(E);P0=N.laws(cand);assert E==P0;checks+=len(E)*C
 assert P0==reference_laws(cache,M1,3,-2,2);checks+=len(E)*C
 if j==0:assert E[0]==explicit(M1,Q[0]);checks+=C
 ns,st=P.build(N,candidate=cand);launch.append(st)
 for (i,H),(p,X) in zip(A,scan(ns)):
  assert i==p;L=defaultdict(F)
  for q,w,D in H:
   for l,ys in D.items():L[l]+=F(w)*sum(E[q][y]for y in ys)
  assert set(L)==set(X)
  for l,p1 in L.items():in_interval(p1,X[l]);checks+=1
 z,st=N.probs([(cache.roots[0],()),(cache.roots[5],tuple(range(C)))],candidate=cand)
 in_interval(F(0),z[0]);in_interval(F(1),z[1]);checks+=2
 if j==1:N.commit()
# Rejected candidate cannot be exported; prior committed state unaffected.
try:N.run(Weighted(W.model,{(0,1):3}),candidate=True);raise AssertionError('out-of-envelope admitted')
except NativeRefusal:pass
try:N.laws(True);raise AssertionError('stale candidate exported')
except ValueError:pass
base=N.laws();assert base==reference_laws(cache,W2,3,-2,2);checks+=len(Q)*C
N.close()
for f in (lambda:GraphCache(Q,C,budget=Budget(pair_cap=2)),lambda:WCA(sys.argv[1]if len(sys.argv)>1 else './libwca_graph.so',cache,W,k=3,lo=-2,hi=2,memory=1)):
 try:f();raise AssertionError('resource refusal missed')
 except NativeRefusal:checks+=1
print(json.dumps(dict(status='PASS',scope='constructed same weighted law, graph quotient, every native class and sparse NSL event, all-use exact commits; no data',cache=cache.stats,plan=N.plan,launch_plan=P.stats,runs=runs,launch=launch,independent_reference_seconds=refs,checks=checks,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,total_seconds=perf_counter()-T),indent=2))

