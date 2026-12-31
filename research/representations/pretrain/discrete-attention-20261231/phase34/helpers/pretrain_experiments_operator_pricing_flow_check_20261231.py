"""Exhaustive independent rational grid flow tests, no real data."""
import random,itertools,json
from fractions import Fraction as F
from collections import defaultdict
from operator_price import Event,value,event_extreme
from operator_flow import *
r=random.Random(292);A=(65,66);W=[bytes(v)for n in range(3)for v in itertools.product(A,repeat=n)]
E0=[Event(k,y)for k in ('prefix','stop')for y in W if len(y)<=1]
def grids(n,D):
 def f(j,m,a):
  if j==n-1:yield a+[m];return
  for k in range(m+1):yield from f(j+1,m-k,a+[k])
 return list(f(0,D,[]))
N=128;checked=0;maxnodes=0;maxseg=0
for _ in range(N):
 D=r.randrange(2,6);G=grids(len(W),D);p=r.choice(G);E={e:F(r.randrange(-5,6),r.randrange(1,4))for e in E0 if r.randrange(2)}
 B={}
 for e in E0:
  if not r.randrange(2):continue
  z=sum(k for y,k in zip(W,p)if e.contains(y));l=r.randrange(z+1);u=r.randrange(z,D+1);B[e]=(F(l,D),F(u,D))
 O=[]
 for v in G:
  if all(l<=F(sum(k for k,y in zip(v,W)if e.contains(y)),D)<=u for e,(l,u)in B.items()):
   O.append(sum(F(k,D)*value(y,E)for k,y in zip(v,W)))
 assert O
 a=solve(E,B,A,True);b=solve(E,B,A,False);assert a['value']==max(O)and b['value']==min(O)
 checked+=2;maxnodes=max(maxnodes,a['nodes']);maxseg=max(maxseg,a['retained_segments'],b['retained_segments'])
# No interval deeper trie: agrees exact universe max/min.
W2=[bytes(v)for n in range(5)for v in itertools.product(A,repeat=n)]
for _ in range(80):
 E={Event('prefix'if r.randrange(2)else'stop',r.choice(W2)):F(r.randrange(-8,9),r.randrange(1,6))for j in range(24)}
 for s in (True,False):
  assert solve(E,{},A,s)['value']==event_extreme(E,A,s)[0];checked+=1
# Tightness independent intervals can overestimate disjoint masses under A.
a=Event('prefix',b'A');b=Event('stop',b'A');c=Event('prefix',b'AB')
R={b:F(1),c:F(1)};B={a:(0,F(1,2)),b:(0,F(1,2)),c:(0,F(1,2))}
assert solve(R,B,A)['value']==F(1,2)
# Inconsistent child lower bounds under parent; absent alphabet event.
assert solve({}, {a:(0,F(1,4)),b:(F(1,2),1)},A) is None
assert solve({}, {Event('prefix',b'Z'):(F(1,5),1)},A) is None
# Root with no outside (every first byte represented) normalization.
assert solve({}, {Event('prefix',b'A'):(0,F(1,4)),Event('prefix',b'B'):(0,F(1,4)),Event('stop',b''):(0,F(1,4))},A) is None
# Group same context, consistency of proper law across prefix/stop.
J=joint_reward_interval({(b'x',b):1,(b'x',c):1},{(b'x',a):(0,F(1,2))},A);assert J['upper']==F(1,2)and J['lower']==0
print(json.dumps(dict(grid_cases=N,exact_extrema_controls=checked,explicit_tightness_infeasible_context=5,max_grid_trie_nodes=maxnodes,max_grid_retained_segments=maxseg)))

