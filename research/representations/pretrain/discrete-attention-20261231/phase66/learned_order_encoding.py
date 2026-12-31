"""Opaque selective commutative associative law induction.
Class characterization: such a binary law equals minimum under a total
order. Learn partial order from raw input/output evidence, with exact
ambiguity. Optional shared group-coordinate representation, not numeral
value or known operation semantics.
"""
from dataclasses import dataclass
from math import gcd
from functools import cached_property,lru_cache
from time import perf_counter
from raw_lexical_odds import put,get
from learned_monoid_encoding import Group
@dataclass(frozen=True)
class Order:
 C:int
 successors:tuple # transitive strict relation bitsets
 def encode(self):
  # Transitive reduction unique for finite DAG: store only covers.
  R=[]
  for u in range(self.C):
   for v in range(self.C):
    if self.successors[u]>>v&1 and not any(self.successors[u]>>w&1 and self.successors[w]>>v&1 for w in range(self.C)):R.append((u,v))
  return b'NOP1'+put(self.C)+put(len(R))+b''.join(put(u)+put(v)for u,v in R)
 @classmethod
 def read(cls,z):
  assert z[:4]==b'NOP1';C,k=get(z,4);n,k=get(z,k);R=[0]*C
  for _ in range(n):u,k=get(z,k);v,k=get(z,k);assert 0<=u<C and 0<=v<C and u!=v;R[u]|=1<<v
  m=close(C,R);assert m is not None and m.encode()==z and k==len(z);return m
 def possible(self,X):
  S=sum(1<<u for u in set(X));return tuple(u for u in sorted(set(X))if not any(self.successors[v]>>u&1 for v in range(self.C)if S>>v&1))
 def predict(self,X):
  Q=self.possible(X);return Q[0]if len(Q)==1 else None
 @cached_property
 def predecessors(self):return tuple(sum(1<<u for u in range(self.C)if self.successors[u]>>v&1)for v in range(self.C))
 def extensions(self,deadline=float('inf')):
  # Exact subset DP, no global runtime claim. Count only ideals,
  # actual reusable cache; refusal is unresolved, not no extensions.
  P=self.predecessors;F=(1<<self.C)-1
  @lru_cache(None)
  def count(S):
   if perf_counter()>=deadline:raise TimeoutError('extension count')
   if S==F:return 1
   return sum(count(S|1<<u)for u in range(self.C)if not S>>u&1 and not(P[u]&~S))
  return count(0),count.cache_info().currsize

def close(C,R):
 assert C>0 and len(R)==C
 R=list(R)
 for k in range(C):
  for u in range(C):
   if R[u]>>k&1:R[u]|=R[k]
 if any(R[u]>>u&1 for u in range(C)):return None
 return Order(C,tuple(R))
def learn_order(C,obs):
 R=[0]*C;t=perf_counter()
 for X,y in obs:
  if y not in X:return None,dict(status='certified nonselective observation',seconds=perf_counter()-t)
  for u in X:
   if u!=y:R[y]|=1<<u
 M=close(C,R)
 if M is None:return None,dict(status='certified precedence cycle',seconds=perf_counter()-t)
 assert all(M.predict(X)==y for X,y in obs)
 return M,dict(status='exact selective order hypothesis',bytes=len(M.encode()),pairs=sum(x.bit_count()for x in M.successors),seconds=perf_counter()-t)

def coordinate_orders(G,deadline=float('inf')):
 """Every affine cyclic coordinate order induced by translation and
 automorphism of a *learned* full cyclic group. In other groups the
 partial DAG fallback remains; not claim exhaustive all total orders."""
 if len(G.moduli)!=1 or not G.total:return
 m=G.moduli[0]
 for u in range(m):
  if gcd(u,m)!=1:continue
  for s in range(m):
   if perf_counter()>=deadline:raise TimeoutError('coordinate menu')
   z=tuple((u*a[0]+s)%m for a in G.A)
   yield u,s,z

def fits(M,Z,reverse=False):
 return all((Z[u]>Z[v]if reverse else Z[u]<Z[v]) for u in range(M.C)for v in range(M.C)if M.successors[u]>>v&1)

if __name__=='__main__':
 obs=[((0,1,2),1),((1,3),1),((0,3),3)];M,j=learn_order(4,obs);assert Order.read(M.encode())==M and M.predict((0,3))==3 and set(M.possible((0,2)))=={0,2}
 n,k=M.extensions();assert n==3
 G=Group((4,),((2,),(0,),(3,),(1,)));assert len(list(coordinate_orders(G)))==8
 print('PASS selective order controls',n,k)
