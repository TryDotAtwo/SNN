"""Exact multi-output all-use block optimum for nonnegative ticket amplitudes.

For fixed feature support, positive ticket unit and total T, every event's new
normalizer is fixed. The numerator factors separate by output. Diminishing
exact multiplicative marginals permit greedy allocation of the T tickets,
also under per-output caps. Actual bounded-composition rank code has fixed
price for each (q,cap,T), so the paid optimum across totals is exact.
"""
from fractions import Fraction as F
from collections import Counter,defaultdict
from functools import lru_cache
from heapq import heappush,heappop
from affine_address_template import uv,zig
import time,math

@lru_cache(None)
def compositions_count(q,T,K):
 if q==0:return int(T==0)
 if T<0 or T>q*K:return 0
 # Inclusion-exclusion from bounded weak-composition generating function.
 return sum((-1)**j*math.comb(q,j)*math.comb(T-j*(K+1)+q-1,q-1)for j in range(min(q,T//(K+1))+1))
def rank(v,T,K):
 q=len(v);r=0
 if sum(v)!=T or any(not 0<=k<=K for k in v):raise ValueError('composition')
 for i,k in enumerate(v):
  for s in range(k):r+=compositions_count(q-i-1,T-s,K)
  T-=k
 return r
def unrank(q,T,K,r):
 if not 0<=r<compositions_count(q,T,K):raise ValueError('rank')
 out=[]
 for i in range(q):
  for k in range(min(K,T)+1):
   n=compositions_count(q-i-1,T-k,K)
   if r<n:out.append(k);T-=k;break
   r-=n
  else:raise AssertionError
 return tuple(out)
def rank_bytes(q,T,K):
 n=compositions_count(q,T,K);return ((n-1).bit_length()+7)//8
def wire(v,K,shift):
 T=sum(v);q=len(v);L=rank_bytes(q,T,K);r=rank(v,T,K)
 return b'TKB1'+uv(q)+uv(K)+uv(T)+uv(zig(shift))+r.to_bytes(L,'little')
def read(data):
 from affine_address_template import readuv,unzig
 if data[:4]!=b'TKB1':raise ValueError('magic')
 q,i=readuv(data,4);K,i=readuv(data,i);T,i=readuv(data,i);s,i=readuv(data,i);L=rank_bytes(q,T,K)
 if i+L!=len(data):raise ValueError('shape')
 return unrank(q,T,K,int.from_bytes(data[i:],'little')),K,unzig(s)
def unit(shift):return F(1<<shift)if shift>=0 else F(1,1<<(-shift))
def optimum(events,q,K,shift,seconds,max_total=None):
 """Events (target id, positive current target mass, positive total mass, multiplicity).
 All events already in actual feature support. Current raw model may have
 arbitrary other learned components. The ticket block replaces that block
 only after removing its old masses from both numerator and denominator.
 """
 start=time.perf_counter();end=start+seconds;eta=unit(shift);E=tuple((y,F(n),F(z),c)for y,n,z,c in events)
 if any(not(0<=y<q and 0<n<=z and c>0)for y,n,z,c in E):raise ValueError('event')
 B=defaultdict(Counter);Z=Counter()
 for y,n,z,c in E:B[y][n]+=c;Z[z]+=c
 def marginal(y,k):
  return math.prod(((n+eta*(k+1))/(n+eta*k))**c for n,c in B[y].items())
 def denominator(T):return math.prod((z/(z+eta*T))**c for z,c in Z.items())
 H=[];v=[0]*q
 for y in range(q):
  if K:heappush(H,(-marginal(y,0),y))
 num=F(1);best=(F(1),0,tuple(v),F(1));R=[];complete=True
 # No-block code is not charged; active block wire includes actual header.
 cap=q*K if max_total is None else min(q*K,max_total)
 for T in range(1,cap+1):
  if time.perf_counter()>=end:complete=False;break
  m,y=heappop(H);num*=-m;v[y]+=1
  if v[y]<K:heappush(H,(-marginal(y,v[y]),y))
  raw=num*denominator(T);L=len(wire(v,K,shift));score=raw/F(1<<(8*L))
  if score>best[0]:best=score,T,tuple(v),raw
  R.append((T,tuple(v),raw,L))
 # Global OFF wins if no strict paid gain. Within fixed total raw optimum
 # exact; greedy tie deterministic, not necessarily lexicographically
 # minimum composition rank among raw-tied vectors.
 return best,dict(complete=complete,totals=len(R),seconds=time.perf_counter()-start),R

def exact_ratio(E,v,shift):
 eta=unit(shift);T=sum(v)
 return math.prod(((n+eta*v[y])/n*z/(z+eta*T))**c for y,n,z,c in E)
def control():
 from itertools import product
 from random import Random
 rnd=Random(0);checks=0
 for _ in range(45):
  q=rnd.randrange(2,5);K=rnd.randrange(1,4);s=rnd.randrange(-4,2);E=[]
  for i in range(6):
   z=F(rnd.randrange(2,15));n=F(rnd.randrange(1,int(z)+1));E.append((rnd.randrange(q),n,z,rnd.randrange(1,4)))
  best,r,R=optimum(E,q,K,s,30)
  ref=defaultdict(lambda:F(0))
  for v in product(range(K+1),repeat=q):
   T=sum(v);z=exact_ratio(E,v,s);ref[T]=max(ref[T],z)
   assert read(wire(v,K,s))==(v,K,s);checks+=1
  assert all(z==ref[T]for T,v,z,L in R)
 # One substantial all-use vector optimum: two output classes improve
 # different observed event groups, with positive reference mass.
 E=[(0,F(1,32),F(1),100),(1,F(1,32),F(1),100),(2,F(3,4),F(1),100)]
 b,r,R=optimum(E,3,3,-3,30)
 return dict(codec_and_allocation_controls=checks,chosen_total=b[1],ticket_vector=b[2],raw_gain_bits=math.log2(b[3].numerator)-math.log2(b[3].denominator),paid_gain_bits=math.log2(b[0].numerator)-math.log2(b[0].denominator),wire=len(wire(b[2],3,-3))if b[1] else 0)
if __name__=='__main__':
 import json;print(json.dumps(control()))
