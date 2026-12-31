"""Gauge-invariant normalized ticket layers, exact all-use block replacement.

For active feature f, p'=(t0*p+t)/D, t0>=1, D=t0+sum(t). A fixed downstream
sequence of normalized mixture layers gives final target mass C*p'+B.
At fixed D,t0 the numerator separates across output ticket counts; exact
greedy decreasing marginals optimize all output weights through downstream layers.
"""
from fractions import Fraction as F
from collections import defaultdict,Counter
from functools import lru_cache
from heapq import heappush,heappop
from affine_address_template import uv,readuv
import math,time
@lru_cache(None)
def count(caps,T):
 if not caps:return int(T==0)
 if T<0 or T>sum(caps):return 0
 return sum(count(caps[1:],T-k)for k in range(min(caps[0],T)+1))
def rank(v,caps):
 T=sum(v);r=0
 for i,k in enumerate(v):
  for j in range(k):r+=count(caps[i+1:],T-j)
  T-=k
 return r
def unrank(caps,T,r):
 if not 0<=r<count(caps,T):raise ValueError('rank')
 v=[]
 for i,c in enumerate(caps):
  for k in range(min(c,T)+1):
   n=count(caps[i+1:],T-k)
   if r<n:v.append(k);T-=k;break
   r-=n
  else:raise AssertionError
 return tuple(v)
def wire(t0,v,K):
 q=len(v);D=t0+sum(v);u=(t0-1,)+tuple(v);caps=(K-1,)+(K,)*q;n=count(caps,D-1);L=((n-1).bit_length()+7)//8
 return b'ITL1'+uv(q)+uv(K)+uv(D)+rank(u,caps).to_bytes(L,'little')
def read(b):
 if b[:4]!=b'ITL1':raise ValueError('magic')
 q,i=readuv(b,4);K,i=readuv(b,i);D,i=readuv(b,i);caps=(K-1,)+(K,)*q;n=count(caps,D-1);L=((n-1).bit_length()+7)//8
 if len(b)!=i+L:raise ValueError('shape')
 t=unrank(caps,D-1,int.from_bytes(b[i:],'little'));return t[0]+1,t[1:],K
def law(p,t0,v):
 D=t0+sum(v)
 if t0<1 or any(k<0 for k in v):raise ValueError('tickets')
 return tuple((t0*x+k)/D for x,k in zip(p,v))
def score(events,t0,v):
 # Each event is (target, before-target probability, downstream scalar C,
 # downstream additive target term B, multiplicity), all exact rationals.
 D=t0+sum(v)
 return math.prod((C*(t0*p+v[y])/D+B)**n for y,p,C,B,n in events)
def block_opt(events,q,K,seconds,base_wire_bytes=0):
 E=tuple((y,F(p),F(C),F(B),n)for y,p,C,B,n in events);start=time.perf_counter();end=start+seconds
 if any(not(0<=y<q and 0<p<=1 and 0<C<=1 and 0<=B<=1-C and n>0)for y,p,C,B,n in E):raise ValueError('event')
 base=score(E,1,(0,)*q);best=(F(1),1,(0,)*q,base);rows=[];complete=True
 # Both base reserve and output tickets use actual cap K. D range derived.
 for D in range(2,(q+1)*K+1):
  for t0 in range(max(1,D-q*K),min(K,D-1)+1):
   if time.perf_counter()>=end:complete=False;break
   G=defaultdict(Counter);den=F(1)
   for y,p,C,B,n in E:G[y][(C*t0*p+B*D,C)]+=n;den/=D**n
   num=math.prod(a**n for H in G.values()for (a,c),n in H.items())
   def marginal(y,k):
    return math.prod(((a+c*(k+1))/(a+c*k))**n for (a,c),n in G[y].items())
   H=[];v=[0]*q
   for y in range(q):heappush(H,(-marginal(y,0),y))
   for j in range(D-t0):
    r,y=heappop(H);num*=-r;v[y]+=1
    if v[y]<K:heappush(H,(-marginal(y,v[y]),y))
   p=num*den;v=tuple(v);w=len(wire(t0,v,K))+base_wire_bytes;ratio=p/base/F(1<<(8*w));rows.append((D,t0,v,p,w))
   if ratio>best[0]:best=ratio,t0,v,p
  if not complete:break
 return best,dict(complete=complete,blocks=len(rows),seconds=time.perf_counter()-start),rows
def downstream(layers,active,y):
 # Suffix after candidate block: p_final(y)=C p_candidate(y)+B.
 C=F(1);B=F(0)
 for (t0,v),a in zip(layers,active):
  if not a:continue
  D=t0+sum(v);C*=F(t0,D);B=(t0*B+v[y])/D
 return C,B
def control():
 from itertools import product
 from random import Random
 rnd=Random(0);checks=0
 for j in range(30):
  q=rnd.randrange(2,5);K=rnd.randrange(1,4)
  E=[]
  for i in range(5):
   z=rnd.randrange(1,5);C=F(z,5);B=(1-C)*F(rnd.randrange(2),1)
   E.append((rnd.randrange(q),F(rnd.randrange(1,5),5),C,B,rnd.randrange(1,4)))
  b,r,R=block_opt(E,q,K,30);assert r['complete']
  M=defaultdict(lambda:F(0))
  for t0 in range(1,K+1):
   for v in product(range(K+1),repeat=q):
    D=t0+sum(v);p=score(E,t0,v);M[D,t0]=max(M[D,t0],p)
    assert read(wire(t0,v,K))==(t0,v,K);checks+=1
  assert all(p==M[D,t0]for D,t0,v,p,w in R)
 # Downstream multiple overlapping gate layers, direct normalized law parity.
 X=(F(1,4),F(1,2),F(1,4));L=[(1,(1,2,0)),(2,(0,1,1))]
 for y in range(3):
  for G in product((False,True),repeat=len(L)):
   C,B=downstream(L,G,y);P=X
   for (t,v),a in zip(L,G):
    if a:P=law(P,t,v)
   assert P[y]==C*X[y]+B
 return dict(exhaustive_codec_and_block_controls=checks)
if __name__=='__main__':
 import json;print(json.dumps(control()))
