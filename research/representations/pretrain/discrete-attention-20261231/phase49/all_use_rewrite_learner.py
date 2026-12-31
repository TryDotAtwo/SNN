"""Exact raw contrast shared-rewrite induction, with no occurrence or span cap.

Every nonempty source fragment u is replaced greedily left-to-right, with
nonoverlapping matches, by the same v. Each contrast is an independent raw
paired observation; all contexts share one tied rule. This is a finite model
class, not unrestricted semantic substitution.
"""
from collections import defaultdict
from affine_address_template import uv,encstr
import time

def apply(y,u,v):
 if not u:raise ValueError('empty source rewrite')
 R=[];i=0
 while i<len(y):
  if tuple(y[i:i+len(u)])==u:R.extend(v);i+=len(u)
  else:R.append(y[i]);i+=1
 return tuple(R)
def menu(y,z):
 y,z=tuple(y),tuple(z)
 if y==z:return None # identity alone does not place a finite bound on unseen u
 if not y:return frozenset()
 # Each distinct nonempty substring is a possible source fragment.
 starts={}
 for i in range(len(y)):
  for j in range(i+1,len(y)+1):starts.setdefault(y[i:j],[]).append(i)
 R=set();delta=len(z)-len(y)
 for u,J in starts.items():
  n=0;end=0
  for j in J:
   if j>=end:n+=1;end=j+len(u)
  if delta%n:continue
  m=len(u)+delta//n
  if m<0:continue
  p=J[0]
  if z[:p]!=y[:p]or p+m>len(z):continue
  v=z[p:p+m]
  if u!=v and apply(y,u,v)==z:R.add((u,v))
 return frozenset(R)
def intersect(contrasts):
 P=tuple((tuple(y),tuple(z))for y,z in contrasts)
 nontriv=[(y,z)for y,z in P if y!=z]
 if not nontriv:return None
 y,z=min(nontriv,key=lambda q:(len(q[0]),len(q[1]),q))
 S=menu(y,z)
 for Y,Z in P:
  S=frozenset((u,v)for u,v in S if apply(Y,u,v)==Z)
  if not S:break
 return S

def source_contrasts(pairs):
 """Exact leave-one-coordinate-out intervention index with a star per class.

 No claim all pairwise source substitutions were observed. Each star edge is a
 directly observed raw pair and covers its context without quadratic all pairs.
 """
 G=defaultdict(dict)
 for x,y in pairs:
  x,y=tuple(x),tuple(y)
  for i,w in enumerate(x):
   k=(len(x),i,x[:i]+x[i+1:]);D=G[k]
   if w in D and D[w]!=y:raise ValueError('nonfunction')
   D[w]=y
 R=defaultdict(list)
 for k,D in G.items():
  if len(D)<2:continue
  a=min(D);y=D[a]
  for b,z in D.items():
   if b!=a:R[a,b].append((y,z))
 return dict(R),len(G)
def rule_code(u,v):
 return uv(len(u))+b''.join(map(encstr,u))+uv(len(v))+b''.join(map(encstr,v))
def learn(pairs,seconds):
 start=time.perf_counter();R,n=source_contrasts(pairs)
 # More repeated directly observed contexts first; no evidence declared for
 # pairs not finished in the actual resource budget.
 out={};complete=True
 for a,P in sorted(R.items(),key=lambda q:(-len(q[1]),q[0])):
  if time.perf_counter()-start>=seconds:complete=False;break
  S=intersect(P);out[a]=S
 return out,dict(complete=complete,classes=n,observed_edges=len(R),evaluated=len(out),inconsistent=sum(S==frozenset()for S in out.values()),unique=sum(S is not None and len(S)==1 for S in out.values()),unknown=sum(S is None for S in out.values()),seconds=time.perf_counter()-start)
def selftest():
 from itertools import product
 import random
 # Independent exhaustive small source/target rule checks:
 # all u substrings, v from complete alphabet words up to observed target
 # length, compare resulting identical transformation to finite menu.
 A=('a','b');checks=0
 X=[x for n in range(4)for x in product(A,repeat=n)]
 for y in X:
  if not y:continue
  for z in X:
   if y==z:continue
   got=menu(y,z);ref={(u,v)for u in X if u and len(u)<=len(y)for v in X if apply(y,u,v)==z}
   assert got==ref,(y,z,got,ref);checks+=1
 # Distinct opaque contexts, same source edit, target has repeated disjoint uses.
 P=[]
 def target(x):
  a,b,c=x;z=('R','S')if b=='a'else('T',)
  return (a,)+z+(c,)+z+('end',)
 for a,c in [('l','r'),('m','n'),('r','m')]:
  for b in ('a','b'):
   x=(a,b,c);P.append((x,target(x)))
 R,r=learn(P,30);S=R['a','b'];assert S==frozenset({(('R','S'),('T',))})
 x=('new','a','other');xx=('new','b','other')
 assert apply(target(x),*next(iter(S)))==target(xx)
 return dict(exhaustive=checks,shared_unique=True,source_contexts=3,rule_wire=len(rule_code(*next(iter(S)))),unseen_context=True,report=r)
if __name__=='__main__':
 import json;print(json.dumps(selftest()))
