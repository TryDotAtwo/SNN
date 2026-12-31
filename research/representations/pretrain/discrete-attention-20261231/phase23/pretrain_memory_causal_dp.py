"""Finite passive forecasting DAG. No model is fitted to or read from previous real tests.
Rows: ('chance'|'read'|'write'|'end', new_version_or_None, ((p,next,rewards_per_resident),...)).
An observed trace is independent of which versions are retained; rewards are for actual retained versions.
General reference permits dropping a version only by discarding it. One-slot opportunity code for a full
finite known law, not a promise that a small/accurate deployable predictive distribution exists."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations

def power(a,k):
 for l in range(min(k,len(a))+1):
  yield from combinations(a,l)

def validate(nodes,keys):
 for i,(kind,new,edges) in enumerate(nodes):
  if kind not in ('chance','read','write','end'):raise ValueError('kind')
  if kind=='end':
   if edges:raise ValueError('terminal')
   continue
  if not edges or sum(p for p,_,_ in edges)!=1:raise ValueError('normalize')
  if kind=='write' and new not in keys:raise ValueError('birth')
  for p,j,r in edges:
   if not isinstance(p,(int,F)) or p<0 or j<=i or j>=len(nodes) or (kind!='read' and r) or any(v not in keys for v in r):raise ValueError('causal DAG')

def full(nodes,keys,k):
 validate(nodes,keys)
 if k<0:raise ValueError('capacity')
 @lru_cache(None)
 def V(i,held):
  kind,new,E=nodes[i];has=set(held)
  if kind=='end':return F(0),tuple()
  if kind=='write':
   x=keys[new];has={v for v in has if keys[v]!=x};has.add(new)
  best=None
  for take in power(sorted(has),k):
   z=sum(p*(sum(r.get(v,0) for v in take)+V(j,take)[0]) for p,j,r in E)
   if best is None or z>best[0]:best=z,take
  return best
 return lambda i,held:V(i,tuple(sorted(set(held))))

def one(nodes,keys):
 validate(nodes,keys);act={}
 @lru_cache(None)
 def D(i,v):
  kind,u,E=nodes[i]
  if kind=='end':return F(0)
  def tail(x):return sum(p*D(j,x) for p,j,r in E)
  if kind=='write':
   a=tail(u) # D nonnegative; here admission/holding costs zero
   if v is None or keys[v]==keys[u]:act[i,v]=u;return F(0)
   b=tail(v);act[i,v]=v if b>a else u;return max(F(0),b-a)
  if v is None:act[i,v]=None;return F(0)
  keep=sum(p*(r.get(v,0)+D(j,v)) for p,j,r in E)
  act[i,v]=v if keep>=0 else None
  return max(F(0),keep)
 @lru_cache(None)
 def B(i):
  kind,u,E=nodes[i]
  if kind=='end':return F(0)
  v=sum(p*B(j) for p,j,_ in E)
  return v+(sum(p*D(j,u) for p,j,_ in E) if kind=='write' else 0)
 def decision(i,v):D(i,v);return act.get((i,v),None)
 return B,D,decision

def check():
 import random
 rng=random.Random(7);cases=0
 for rep in range(100):
  n=6;keys={v:rng.randrange(3) for v in range(n)};rows=[]
  for i in range(n):
   kind=rng.choice(('chance','write','read'));u=i if kind=='write' else None;cost=rng.randrange(1,5)
   R=lambda:{v:F(rng.randrange(-2,4),cost) for v in range(n)} if kind=='read' else {}
   a,b=(rng.randrange(i+1,n+1) for _ in (0,1))
   rows.append((kind,u,((F(1,3),a,R()),(F(2,3),b,R()))))
  rows.append(('end',None,()));V=full(rows,keys,1);B,D,_=one(rows,keys)
  for i in range(n+1):
   for v in (None,*range(n)):
    h=() if v is None else (v,);assert B(i)+D(i,v)==V(i,h)[0];cases+=1
 # One true exogenous future is revealed after the disputed admission at time0.
 # At branch 1 or 2 a common extremely useful item is born; thus only ONE old survivor fits;
 # the best choice of x vs y today depends on WHICH other option is already held.
 A,Bb,X,Y,T=range(5);keys={v:v for v in range(5)};P=F(1,2)
 rows=[('write',Y,((P,1,{}),(P,2,{}))),('write',T,((1,3,{}),)),('write',T,((1,4,{}),)),
       ('read',None,((1,5,{T:100,A:10,X:4}),)),('read',None,((1,5,{T:100,Bb:10,Y:4}),)),('end',None,())]
 V=full(rows,keys,2);a=V(0,(A,X));b=V(0,(Bb,X));assert a==(107,(A,Y)) and b==(107,(Bb,X))
 return dict(exact_value_identites=cases,context_A_kept=list(a[1]),context_B_kept=list(b[1]),optimal_expected_value_both=int(a[0]))
if __name__=='__main__':print(check())
