"""Proper raw-string law with learned invertible coordinates and exact tied evidence.

Unit-mass Dirichlet-process prior with a declared proper literal/payload base.
No gold target segmentation; observed token delimiter is part of the model.
Unseen keys/lengths/slots fall back to the proper base, including infinite tail.
"""
from fractions import Fraction as F
from collections import Counter,defaultdict
from itertools import combinations
from affine_address_template import encstr,uv
from functional_support_learner import support_code,value
from learned_output_coordinates import split
import time,math

def base(v,d,A,j):
 if d is None:return F(1,len(A)+1)if v is None or v in A else F(0)
 if v is None:return F(1,2)if j else F(0)
 if not isinstance(v,tuple)or any(t not in A or t==d for t in v):return F(0)
 k=len(A)-1
 # Fair prefix-length code, followed by uniformly coded symbols.
 if k==0:return (F(1)if not v else F(0))*(F(1,2)if j else 1)
 return F(1,2)**(len(v)+1)*F(1,k)**len(v)*(F(1,2)if j else 1)
def base_payload_prefix(r,d,A,j):
 if any(t not in A or t==d for t in r):return F(0)
 k=len(A)-1
 if k==0:return (F(1)if not r else F(0))*(F(1,2)if j else 1)
 return F(1,2*k)**len(r)*(F(1,2)if j else 1)

def tables(rows,S):
 T=defaultdict(Counter)
 for x,v in rows:T[tuple(x[i]for i in S)][v]+=1
 return dict(T)
def evidence(T,d,A,j,alpha):
 z=F(1)
 for C in T.values():
  n=sum(C.values())
  for v,k in C.items():
   a=alpha*base(v,d,A,j)
   if not a:return F(0)
   for i in range(k):z*=a+i
  for i in range(n):z/=alpha+i
 return z
def data_score(rows,d,A,j,alpha,deadline):
 n=len(rows[0][0]);best=None;checks=0;complete=True
 for k in range(n+1):
  for S in combinations(range(n),k):
   if time.perf_counter()>=deadline:complete=False;break
   b=support_code(S);upper=F(1,1<<(8*len(b)))
   if best is not None and upper<best[0]:continue
   T=tables(rows,S);e=evidence(T,d,A,j,alpha);s=e*upper;checks+=1
   q=(s,b,S,T,e)
   if best is None or s>best[0]or(s==best[0]and b<best[1]):best=q
  if not complete:break
 return best,checks,complete

class Chart:
 def __init__(self,d,A,alpha,G):
  self.d=d;self.A=tuple(A);self.alpha=F(alpha);self.G=G
 def counts(self,x,j):
  g=self.G.get(len(x),())
  if j>=len(g):return {}
  S,T=g[j];return T.get(tuple(x[i]for i in S),{})
 def prob(self,x,j,v):
  C=self.counts(x,j);return (C.get(v,0)+self.alpha*base(v,self.d,self.A,j))/(sum(C.values())+self.alpha)
 def pp(self,x,j,r):
  C=self.counts(x,j)
  return (sum(n for v,n in C.items()if v is not None and v[:len(r)]==r)+self.alpha*base_payload_prefix(r,self.d,self.A,j))/(sum(C.values())+self.alpha)
 def prefix(self,x,u):
  z=F(1)
  if self.d is None:
   for j,v in enumerate(u):z*=self.prob(x,j,v)
   return z
  L=split(u,self.d)
  for j,v in enumerate(L[:-1]):z*=self.prob(x,j,v)
  return z*self.pp(x,len(L)-1,L[-1])
 def stop(self,x,y):
  z=F(1);L=split(y,self.d)
  for j,v in enumerate(L):z*=self.prob(x,j,v)
  return z*self.prob(x,len(L),None)
 def structural_code(self):
  # A is a fixed input contract; includes all learned chart and supports.
  b=(b'\0'if self.d is None else b'\1'+encstr(self.d))+uv(len(self.G))
  for n,g in sorted(self.G.items()):
   b+=uv(n)+uv(len(g))+b''.join(support_code(S)for S,T in g)
  return b
 def checkpoint(self):
  # Includes actual alphabet and prior rational, every count and key.
  b=bytearray(b'POC1')+uv(len(self.A))+b''.join(map(encstr,self.A))+uv(self.alpha.numerator)+uv(self.alpha.denominator)+self.structural_code()
  for n,g in sorted(self.G.items()):
   for S,T in g:
    b+=uv(len(T))
    for key,C in sorted(T.items()):
     b+=b''.join(map(encstr,key))+uv(len(C))
     for v,k in sorted(C.items(),key=lambda t:value(t[0])):b+=value(v)+uv(k)
  return bytes(b)

def fit(pairs,A,seconds,alpha=F(1)):
 P=tuple((tuple(x),tuple(y))for x,y in pairs);A=tuple(A);assert len(set(A))==len(A)and A and alpha>0
 assert all(t in A for _,y in P for t in y)
 start=time.perf_counter();deadline=start+seconds;best=None;R=[]
 for d in [None]+sorted({t for _,y in P for t in y}):
  if time.perf_counter()>=deadline:break
  G={};H=defaultdict(list)
  for x,y in P:H[len(x)].append((x,split(y,d)))
  e=F(1);checks=0;complete=True
  for n,rows in sorted(H.items()):
   g=[];m=max(len(y)for _,y in rows)+1
   for j in range(m):
    # Observe only actual emitted symbols and first STOP, not synthetic post-STOP rows.
    Z=[(x,y[j]if j<len(y)else None)for x,y in rows if j<=len(y)]
    q,k,yes=data_score(Z,d,A,j,alpha,deadline);checks+=k;complete&=yes
    if q is None:break
    _,_,S,T,p=q;e*=p;g.append((S,T))
   if len(g)!=m:break
   G[n]=g
  if len(G)!=len(H):R.append(dict(delimiter=d,complete=False,checks=checks));break
  C=Chart(d,A,alpha,G);b=C.structural_code();score=e*F(1,1<<(8*len(b)))
  r=dict(delimiter=d,complete=complete,checks=checks,structure_bytes=len(b),checkpoint_bytes=len(C.checkpoint()),paid_bits=-math.log2(score.numerator)+math.log2(score.denominator))
  R.append(r)
  if best is None or score>best[0]:best=score,C
 return None if best is None else best[1],R

def control():
 from itertools import product
 n=4
 def y(x):return tuple(t for bit in x for t in (('a','#')if bit=='1'else('#',)))
 P=[(x,y(x))for x in product('01',repeat=n)];A=('#','a')
 C,R=fit(P,A,30)
 # Check raw prefix identity on seen and unseen contexts, including empty and
 # delimiter-ending prefixes. This is exact Fractions, no sampling.
 checks=0
 for x in [('0',)*n,('1',)*n,('2',)*n,('0',)*2]:
  assert C.prefix(x,())==1
  for k in range(6):
   for u in product(A,repeat=k):
    assert C.prefix(x,u)==C.stop(x,u)+sum(C.prefix(x,u+(t,))for t in A);checks+=1
 return dict(selected=C.d,controls=checks,arms=R)
if __name__=='__main__':
 import json;print(json.dumps(control()))

def read(data):
 from affine_address_template import readuv,readstr
 if data[:4]!=b'POC1':raise ValueError('magic')
 m,i=readuv(data,4);A=[]
 for _ in range(m):t,i=readstr(data,i);A.append(t)
 a,i=readuv(data,i);b,i=readuv(data,i);alpha=F(a,b)
 tag=data[i];i+=1
 if tag==0:d=None
 elif tag==1:d,i=readstr(data,i)
 else:raise ValueError('chart tag')
 m,i=readuv(data,i);G={}
 for _ in range(m):
  n,i=readuv(data,i);j,i=readuv(data,i);g=[]
  for _ in range(j):
   k,i=readuv(data,i);S=[]
   for _ in range(k):p,i=readuv(data,i);S.append(p)
   g.append((tuple(S),{}))
  G[n]=g
 for n,g in sorted(G.items()):
  for S,T in g:
   m,i=readuv(data,i)
   for _ in range(m):
    k=[]
    for _ in S:t,i=readstr(data,i);k.append(t)
    l,i=readuv(data,i);C={}
    for _ in range(l):
     tag=data[i];i+=1
     if tag==0:v=None
     elif tag==1:v,i=readstr(data,i)
     elif tag==2:
      q,i=readuv(data,i);L=[]
      for _ in range(q):t,i=readstr(data,i);L.append(t)
      v=tuple(L)
     else:raise ValueError('value tag')
     c,i=readuv(data,i);C[v]=c
    T[tuple(k)]=C
 if i!=len(data):raise ValueError('trailing bytes')
 return Chart(d,A,alpha,G)
