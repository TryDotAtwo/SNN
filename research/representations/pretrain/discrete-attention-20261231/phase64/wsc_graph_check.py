"""Constructed dual full/success graph cache, all-use and raw NSL consumer.
No corpus; one mask-only/default-toggle/actual full-kernel change sequence.
"""
from wca_graph_cache import GraphCache,Query,NativeRefusal
from wca_graph_native import LaunchPlan,point_value
from wsc_graph_native import WSCNative,dual_reference
from weighted_success_composition import WSC,WSCChart
from weighted_composition_chart import Weighted
from binary_composition_learning import Model,normalize,layer_dag
from random import Random
from collections import defaultdict,Counter
from fractions import Fraction as F
from time import perf_counter
import resource,json,sys,struct

def graph(n,width,seed,ren=0,dup=1):
 r=Random(seed);V=[[(ren,i,j)for j in range(width if i not in (0,n)else 1)]for i in range(n+1)]
 E=[]
 for i in range(n):
  for j,u in enumerate(V[i]):
   for k,v in enumerate(V[i+1]):
    a=r.randrange(-1,5);E.extend((u,v,a)for _ in range(dup if i==n//2 else 1))
 return Query(tuple(E),V[0][0],V[-1][0])
def layer_ref(X,q):
 e,s,t=q;R=WSCChart(X);L,E,V=layer_dag(e,s,t);C=R.C
 if not L:return X.W.model.base,F(0),(F(0),)*C
 A=defaultdict(lambda:[0]*C);S=defaultdict(lambda:[0]*C)
 for u,v,a in E:
  z=[R.d*int(a==c)for c in range(C)]if 0<=a<C else R.B
  for j,x in enumerate(z):A[u,v][j]+=x;S[u,v][j]+=x
 for k in range(2,L+1):
  for i in range(L-k+1):
   j=i+k
   for m in range(i+1,j):
    for u in V[i]:
     for v in V[j]:
      for w in V[m]:
       if (u,w) not in A or (w,v) not in A:continue
       R.full.add_product(A[u,v],A[u,w],A[w,v]);R.success_product(S[u,v],S[u,w],S[w,v])
 z=sum(A[s,t]);P=tuple(F(v,z)for v in S[s,t]);p=sum(P)
 return tuple(x+(1-p)*b for x,b in zip(P,X.W.model.base)),p,P
def tiny_desc(q):
 e,s,t=q;G=defaultdict(list);D=Counter()
 for u,v,a in e:G[u].append((v,a))
 def go(v,w):
  if v==t:D[w]+=1
  else:
   for u,a in G[v]:go(u,w+(a,))
 go(s,());return tuple(sorted(D.items()))
def enclosed(x,z):assert point_value(z[0])<=x<=point_value(z[1]),(x,z)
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
W=Weighted(M,{(0,1):2,(1,0):-2,(2,3):1})
W2=Weighted(Model(S,B,{**M.rows,(2,1):(0,3,(1,4))}),{(0,1):-1,(1,0):-2,(2,3):1})
X0=WSC(W,1,{})
X1=WSC(W,1,{(0,1):(2,),(1,0):(),(2,3):(0,1)})
X2=WSC(W,0,{(0,1):(2,),(1,0):(1,),(2,3):(0,1)})
X3=WSC(W2,0,{(0,1):(1,2),(1,0):(1,2),(2,3):(0,1),(2,1):(0,1,2,3)})
Q=[graph(5,3,12,0),graph(5,3,12,1,3),graph(10,3,17,2),graph(14,3,21,3),Query((),0,1),Query(((0,1,2),(0,1,-4)),0,1)]
cache=GraphCache(Q,C);assert cache.roots[0]==cache.roots[1]
D1={(1,0):(0,1),(2,0):(2,)};D2={(1,0):(1,),(2,0):(0,3)}
A=[(0,[(0,F(1,3),D1),(1,F(2,3),D2)]),(3,[(2,1,{})]),(7,[(3,1,{(2,1):(0,),(2,0):(2,3)})]),(8,[(4,1,{(1,0):(0,2)})])]
P=LaunchPlan(cache,A,9);N=WSCNative(sys.argv[1]if len(sys.argv)>1 else './libwsc_graph.so',cache,X0,k=3,lo=-2,hi=2,memory=64<<20)
checks=0;runs=[];launch=[];refs=[];success=[]
for i,X in enumerate((X0,X1,X2,X3)):
 cand=i>0;R=N.run(X,candidate=cand);runs.append(R)
 if i in (1,2):assert R['full']['reused']==len(cache.nodes) and not R['full']['group_products']
 t=perf_counter();E=tuple(layer_ref(X,q)for q in Q);refs.append(perf_counter()-t)
 assert E==N.details(cand)==dual_reference(cache,X,3,-2,2);checks+=2*len(E)*(2*C+1)
 d=tiny_desc(Q[0]);assert WSCChart(X).laws([d])[d]==E[0];checks+=2*C+1
 I=N.success(cache.roots,candidate=cand);success.append([str(e[1])for e in E])
 for e,z in zip(E,I):enclosed(e[1],z);checks+=1
 ns,st=P.build(N,candidate=cand);launch.append(st)
 for (i0,H),(p,Y) in zip(A,scan(ns)):
  assert i0==p;L=defaultdict(F)
  for q,w,D in H:
   for l,ys in D.items():L[l]+=F(w)*sum(E[q][0][y]for y in ys)
  assert set(L)==set(Y)
  for l,p1 in L.items():enclosed(p1,Y[l]);checks+=1
 if cand:N.commit()
assert N.details()==dual_reference(cache,X3,3,-2,2)
try:N.run(WSC(Weighted(W.model,{(0,1):3}),1,{}),candidate=True);raise AssertionError('outside envelope accepted')
except NativeRefusal:checks+=1
try:N.details(True);raise AssertionError('stale dual candidate')
except ValueError:checks+=1
assert N.details()==dual_reference(cache,X3,3,-2,2);N.close()
print(json.dumps(dict(status='PASS',scope='constructed exact dual WSC1 law incl zero success, mask changes, full unchanged reuse, all-use kernel edits, proper NSL events; no data',cache=cache.stats,plan=N.plan,runs=runs,launch=launch,independent_reference_seconds=refs,success=success,checks=checks,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,total_seconds=perf_counter()-T),indent=2))

