"""Generic shared latent program evidence and exact finite disambiguation costs.
Worlds and possible program outputs supplied by caller; no task-specific labels.
"""
from fractions import Fraction as Q
from collections import defaultdict,Counter
from functools import lru_cache
from itertools import combinations,product
from random import Random
import math,json,time

def evidence(pi,law,y):
 """law[a][j] is proper mapping output->mass in world a; same j across worlds."""
 K=len(pi);assert sum(pi)==1 and all(x>=0 for x in pi)
 assert all(len(a)==K and all(sum(d.values())==1 and all(x>=0 for x in d.values())for d in a)for a in law)
 P=[[law[a][j].get(x,Q(0))for j in range(K)]for a,x in enumerate(y)];Z=[sum(p*r for p,r in zip(pi,a))for a in P]
 tied=sum(pi[j]*math.prod(a[j]for a in P)for j in range(K));ind=math.prod(Z)
 if ind:
  posterior=[[p*r/z for p,r in zip(pi,a)]for a,z in zip(P,Z)]
  agreement=sum(math.prod(a[j]for a in posterior)/pi[j]**(len(P)-1)for j in range(K)if pi[j])
  assert tied==ind*agreement
 else:agreement=None;assert tied==0
 return tied,ind,agreement

def partition(H,world):
 q=defaultdict(list)
 for j in H:q[world[j]].append(j)
 return tuple(tuple(v)for v in q.values())
def quotient(worlds,K):
 R=defaultdict(list)
 for j in range(K):R[tuple(x[j]for x in worlds)].append(j)
 return tuple(tuple(v)for v in R.values())
def robust_tree(worlds,cost,prior=None):
 """Exact minimal adaptive cost to identify quotient class; arbitrary nonnegative costs.
 No prior defaults to minimax, not fabricated equal model probabilities.
 """
 K=len(worlds[0]);C=quotient(worlds,K);rep=[c[0]for c in C];W=[tuple(w[j]for j in rep)for w in worlds];M=len(rep)
 if prior is not None:
  assert all(p>=0 for p in prior)and sum(prior)>0 and len(prior)==K
  p=[sum(prior[j]for j in c)for c in C]
 @lru_cache(None)
 def solve(H):
  if len(H)<=1:return Q(0),None
  best=None
  for i,w in enumerate(W):
   P=partition(H,w)
   if len(P)<2:continue
   child=[(a,solve(a))for a in P]
   if prior is None:val=cost[i]+max(v[0]for a,v in child)
   else:
    z=sum(p[j]for j in H)
    if not z:val=cost[i]+max(v[0]for a,v in child)
    else:val=cost[i]+sum(sum(p[j]for j in a)*v[0]for a,v in child)/z
   if best is None or val<best[0]:best=(val,(i,tuple(child)))
  assert best is not None;return best
 return C,solve(tuple(range(M))),solve.cache_info().currsize

def nonadaptive_cover(worlds,cost):
 """Exact weighted test cover on the identifiable quotient; exponential pairs."""
 C=quotient(worlds,len(worlds[0]));rep=[c[0]for c in C];pairs=list(combinations(rep,2));mask=[]
 for w in worlds:mask.append(sum(1<<i for i,(a,b)in enumerate(pairs)if w[a]!=w[b]))
 all0=(1<<len(pairs))-1
 @lru_cache(None)
 def solve(left):
  if not left:return Q(0),()
  best=None
  for i,x in enumerate(mask):
   if not x&left:continue
   w,L=solve(left&~x);t=(w+cost[i],(i,)+L)
   if best is None or t<best:best=t
  assert best is not None;return best
 return C,solve(all0),solve.cache_info().currsize

def rational_sqrt_upper(x,bits):
 if not x:return Q(0)
 S=1<<bits
 # integer floor then exact directed ceil; no floating roots.
 u=math.isqrt(x.numerator*S*S//x.denominator)
 return Q(u if u*u*x.denominator==x.numerator*S*S else u+1,S)
def affinity_upper(p,q,bits):
 return min(Q(1),sum(rational_sqrt_upper(p[y]*q.get(y,Q(0)),bits)for y in p))
def wrong_probability_bound(pi,law,j,k,bits=64):
 """Likelihood-ratio test bound; use pi=None for prior-free equal-score rule."""
 c=Q(1)if pi is None else rational_sqrt_upper(pi[k]/pi[j],bits)
 for a in law:c*=affinity_upper(a[j],a[k],bits)
 return min(Q(1),c)
def test():
 t=time.perf_counter();rng=Random(485);n=0;m=0;ad=0
 for K in range(1,6):
  for A in range(1,5):
   def cat(n):v=[rng.randrange(1,8)for _ in range(n)];return {i:Q(x,sum(v))for i,x in enumerate(v)}
   pi=list(cat(K).values());law=[[cat(3)for j in range(K)]for a in range(A)];Z=I=Q(0)
   for y in product(range(3),repeat=A):
    x,z,r=evidence(pi,law,y);Z+=x;I+=z;n+=1
   assert Z==I==1
   if K>1:
    for j,k in combinations(range(K),2):
     true=Q(0)
     for y in product(range(3),repeat=A):
      p=math.prod(law[a][j][z]for a,z in enumerate(y));q=math.prod(law[a][k][z]for a,z in enumerate(y))
      if pi[k]*q>=pi[j]*p:true+=p
     assert true<=wrong_probability_bound(pi,law,j,k);m+=1
 for K in range(2,7):
  for _ in range(8):
   W=[tuple(rng.randrange(3)for _ in range(K))for i in range(K+1)];c=[Q(rng.randrange(1,8))for _ in W];C,(v,tree),s=robust_tree(W,c);D,(r,plan),p=nonadaptive_cover(W,c);assert C==D and v<=r
   # Independently brute force all subsets for nonadaptive optimum.
   z=min(sum(c[i]for i in range(len(W))if mask>>i&1)for mask in range(1<<len(W))if len({tuple(W[i][H[0]]for i in range(len(W))if mask>>i&1)for H in C})==len(C));assert r==z;ad+=1
 # Each world individually has an exact program but no shared program can
 # explain observed pair, despite proper independent latent mixture.
 p=[Q(1,2),Q(1,2)];law=[[{0:Q(1)},{1:Q(1)}],[{0:Q(1)},{1:Q(1)}]];assert evidence(p,law,[0,1])==(Q(0),Q(1,4),Q(0))
 out=dict(exact_joint_assignments=n,affinity_bound_checks=m,decision_selector_controls=ad,seconds=time.perf_counter()-t,scope='generic manufactured finite programs, exact rational; no natural dataset or fitted quality')
 open('multiworld_program_check.json','w').write(json.dumps(out,indent=2));print(out)
if __name__=='__main__':test()
