"""Exact tied macro template from already observed child input/output pairs.

Raw output template is a finite sequence of literal token or whole child
references (reorder/repeat/delete). Product cursor DAG; actual byte cost
Pareto by payload and atom count. Counterexample-guided row generation proves
full-menu optimum without building massive product unless needed.
"""
from affine_address_template import uv,encstr
from collections import defaultdict
from heapq import heappush,heappop
from itertools import count
import time
def atom(a,token=encstr):return b'\0'+token(a[1])if a[0]==0 else b'\1'+uv(a[1])
def wire(T,token=encstr):return uv(len(T))+b''.join(atom(a,token)for a in T)
def apply(T,C):return tuple(z for a in T for z in ((a[1],)if a[0]==0 else C[a[1]]))
def solve(rows,deadline,token=encstr):
 R=tuple((tuple(map(tuple,C)),tuple(y))for C,y in rows)
 if not R:return (),dict(status='optimal',nodes=0)
 m=len(R);k=len(R[0][0]);assert all(len(C)==k for C,y in R)
 end=tuple(len(y)for C,y in R);start=(0,)*m;D=defaultdict(dict);Q=[];s=count();nodes=pruned=0
 def offer(p,c,T):
  nonlocal pruned
  j=len(T);A=D[p]
  if any(a<=c and b<=j for a,b in A):pruned+=1;return
  for a,b in tuple(A):
   if c<=a and j<=b:del A[a,b]
  A[c,j]=T;heappush(Q,(c+len(uv(j)),next(s),p,c,T))
 offer(start,0,())
 while Q:
  if time.perf_counter()>=deadline:return None,dict(status='unresolved',nodes=nodes,pruned=pruned)
  n,_,p,c,T=heappop(Q)
  if D[p].get((c,len(T)))!=T:continue
  nodes+=1
  if p==end:assert len(wire(T,token))==n;return T,dict(status='optimal',nodes=nodes,pruned=pruned,wire=n)
  if all(i<len(y)for i,(C,y)in zip(p,R)):
   t=R[0][1][p[0]]
   if all(y[i]==t for i,(C,y)in zip(p,R)):
    a=(0,t);offer(tuple(i+1 for i in p),c+len(atom(a,token)),T+(a,))
  for j in range(k):
   L=tuple(len(C[j])for C,y in R)
   if not any(L):continue
   if all(y[i:i+n]==C[j]for i,n,(C,y)in zip(p,L,R)):
    a=(1,j);offer(tuple(i+n for i,n in zip(p,L)),c+len(atom(a,token)),T+(a,))
 return None,dict(status='infeasible',nodes=nodes,pruned=pruned)
def learn(rows,seconds,token=encstr):
 P=tuple(sorted(set((tuple(map(tuple,C)),tuple(y))for C,y in rows),key=lambda r:(len(r[1]),r)))
 start=time.perf_counter();end=start+seconds
 if not P:return (),dict(status='optimal',rows=0,nodes=0)
 H=[P[0]];nodes=0;rounds=0
 while True:
  T,r=solve(H,end,token);nodes+=r['nodes'];rounds+=1
  if T is None:return None,dict(status=r['status'],rows=len(P),active_rows=len(H),rounds=rounds,nodes=nodes,seconds=time.perf_counter()-start)
  bad=next((p for p in P if apply(T,p[0])!=p[1]),None)
  if bad is None:return T,dict(status='optimal',rows=len(P),active_rows=len(H),rounds=rounds,nodes=nodes,wire=len(wire(T,token)),seconds=time.perf_counter()-start)
  H.append(bad)
def control():
 from itertools import product
 import random
 rnd=random.Random(0);R=[];T=((1,1),(0,'x'),(1,0),(1,1))
 for _ in range(100):
  C=tuple(tuple(rnd.choice('abcd')for i in range(rnd.randrange(5)))for j in range(2))
  R.append((C,apply(T,C)))
 a,r=learn(R,30);assert all(apply(a,C)==y for C,y in R)
 b,s=solve(R,time.perf_counter()+30);assert len(wire(a))==len(wire(b))
 # Small brute reference, all literal/ref atoms up to observed total output length.
 E=[((('a',),('b',)),('b','a')),((('x',),('y',)),('y','x'))]
 G,t=learn(E,30);A=[(0,w)for w in 'abxy']+[(1,0),(1,1)]
 q=min(len(wire(v))for n in range(3)for v in product(A,repeat=n)if all(apply(v,C)==y for C,y in E));assert len(wire(G))==q
 return dict(generated=r,full_product=s,learned=a,small_exact=True)
if __name__=='__main__':
 import json;print(json.dumps(control()))
