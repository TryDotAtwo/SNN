"""Exact learned nonnegative mass arithmetic for tied multi-output blocks.

For arbitrary finite integer mass alphabet, dynamic programming over actual
total mass maximizes the separated numerator. Linear alphabet uses exact
diminishing-margin greedy. Actual codebook and constrained vector rank paid.
"""
from fractions import Fraction as F
from collections import Counter,defaultdict
from functools import lru_cache
from affine_address_template import uv,zig,readuv,unzig
from exact_ticket_block import optimum,unit
import math,time
@lru_cache(None)
def ways(q,t,M):
 if q==0:return int(t==0)
 if t<0 or t>q*M[-1]:return 0
 return sum(ways(q-1,t-a,M)for a in M)
def rank(v,M):
 t=sum(v);q=len(v);r=0
 for i,a in enumerate(v):
  for b in M:
   if b>=a:break
   r+=ways(q-i-1,t-b,M)
  t-=a
 return r
def unrank(q,t,M,r):
 if not 0<=r<ways(q,t,M):raise ValueError('rank')
 v=[]
 for i in range(q):
  for a in M:
   n=ways(q-i-1,t-a,M)
   if r<n:v.append(a);t-=a;break
   r-=n
  else:raise AssertionError
 return tuple(v)
def book(M):
 M=tuple(M);K=len(M)-1
 if M==tuple(range(K+1)):return b'\0'+uv(K)
 if M==tuple(k*k for k in range(K+1)):return b'\1'+uv(K)
 return b'\2'+uv(len(M))+b''.join(map(uv,M))
def wire(v,M,s):
 q=len(v);T=sum(v);L=((ways(q,T,M)-1).bit_length()+7)//8
 return b'MCK1'+uv(q)+book(M)+uv(zig(s))+uv(T)+rank(v,M).to_bytes(L,'little')
def read(data):
 if data[:4]!=b'MCK1':raise ValueError('magic')
 q,i=readuv(data,4);tag=data[i];i+=1;k,i=readuv(data,i)
 if tag==0:M=tuple(range(k+1))
 elif tag==1:M=tuple(j*j for j in range(k+1))
 elif tag==2:
  a=[]
  for _ in range(k):z,i=readuv(data,i);a.append(z)
  M=tuple(a)
 else:raise ValueError('book')
 s,i=readuv(data,i);T,i=readuv(data,i);L=((ways(q,T,M)-1).bit_length()+7)//8
 if i+L!=len(data):raise ValueError('shape')
 return unrank(q,T,M,int.from_bytes(data[i:],'little')),M,unzig(s)
def fit_one(events,q,M,s,seconds):
 M=tuple(M);assert M and M[0]==0 and tuple(sorted(set(M)))==M
 start=time.perf_counter();end=start+seconds;eta=unit(s);E=tuple((y,F(n),F(z),m)for y,n,z,m in events)
 B=defaultdict(Counter);Z=Counter()
 for y,n,z,m in E:B[y][n]+=m;Z[z]+=m
 best=(F(1),None,F(1));complete=True;nodes=0;R=[]
 def offer(v,raw):
  nonlocal best
  if not sum(v):return
  L=len(wire(v,M,s));v0=raw/F(1<<(8*L));R.append((sum(v),v,raw,L))
  if v0>best[0]:best=v0,v,raw
 if M==tuple(range(len(M))):
  # Same numerator optimum per total; reprice actual arithmetic book.
  _,r,rows=optimum(E,q,len(M)-1,s,max(0,end-time.perf_counter()))
  complete=r['complete'];nodes=len(rows)
  for t,v,raw,L in rows:offer(v,raw)
  method='linear greedy'
 else:
  dp={0:(F(1),())}
  for y in range(q):
   A={a:math.prod(((n+eta*a)/n)**m for n,m in B[y].items())for a in M};ND={}
   for T,(p,v) in dp.items():
    for a,r in A.items():
     if time.perf_counter()>=end:complete=False;break
     u=T+a;z=(p*r,v+(a,));nodes+=1
     if u not in ND or z[0]>ND[u][0]or(z[0]==ND[u][0]and z[1]<ND[u][1]):ND[u]=z
    if not complete:break
   if not complete:break
   dp=ND
  if complete:
   for T,(p,v) in dp.items():
    if time.perf_counter()>=end:complete=False;break
    raw=p*math.prod((z/(z+eta*T))**m for z,m in Z.items());offer(v,raw)
  method='finite mass DP'
 return best,dict(method=method,complete=complete,nodes=nodes,totals=len(R),seconds=time.perf_counter()-start),R
def select(E,q,books,shift,seconds):
 start=time.perf_counter();end=start+seconds;best=(F(1),None,None,F(1));reports=[]
 for M in books:
  left=end-time.perf_counter()
  if left<=0:break
  b,r,R=fit_one(E,q,M,shift,left)
  reports.append(dict(codebook=M,paid_bits=math.log2(b[0].numerator)-math.log2(b[0].denominator),**r))
  if b[1]is not None and b[0]>best[0]:best=b[0],b[1],tuple(M),b[2]
 return best,reports
def control():
 from itertools import product
 from random import Random
 from exact_ticket_block import exact_ratio
 rnd=Random(0);checks=0
 for j in range(40):
  q=rnd.randrange(2,5);M=tuple(sorted({0,*[rnd.randrange(1,8)for _ in range(3)]}));s=rnd.randrange(-4,2)
  E=[(rnd.randrange(q),F(rnd.randrange(1,5)),F(6),rnd.randrange(1,4))for _ in range(6)]
  b,r,R=fit_one(E,q,M,s,30);assert r['complete']
  ref=defaultdict(lambda:F(0))
  for v in product(M,repeat=q):
   raw=exact_ratio(E,v,s);ref[sum(v)]=max(ref[sum(v)],raw);assert read(wire(v,M,s))==(v,M,s);checks+=1
  assert all(raw==ref[T]for T,v,raw,L in R)
 E=[(0,F(1,32),F(1),100),(1,F(1,16),F(1),70),(2,F(3,4),F(1),100)]
 b,r=select(E,3,[(0,1,2,3),(0,1,4,9),(0,1,3,7)],-3,30)
 return dict(controls=checks,selected=b[2],weights=b[1],actual_wire=len(wire(b[1],b[2],-3))if b[1]is not None else 0,reports=r)
if __name__=='__main__':
 import json;print(json.dumps(control()))
