"""Exact finite arithmetic interval path code for uniform full
semantic program alphabet and shared vs independent DP count banks.
This encodes *observed latent program ID sequences*, NOT raw byte
observations or a persistent posterior checkpoint."""
from shared_dp_core import *
from pbl_core import vint,vi
from math import log2
class CDF:
 def __init__(self,M,alpha=1):
  self.M=M;self.a=F(alpha);self.n=0;self.count=Counter();self.log=Counter()
  if type(M)!=int or M<1 or self.a<=0:raise ValueError("alphabet")
 def lo(self,f):
  if not 0<=f<=self.M:raise ValueError("program index")
  self.log["cdf_calls"]+=1
  return (self.a*F(f,self.M)+sum(n for x,n in self.count.items()if x<f))/(self.a+self.n)
 def range(self,f):
  if not 0<=f<self.M:raise ValueError("index")
  return self.lo(f),self.lo(f+1)
 def observe(self,f):self.count[f]+=1;self.n+=1
 def find(self,u):
  if not 0<=u<1:raise ValueError("unit")
  a=0;b=self.M
  while a+1<b:
   m=(a+b)//2
   if self.lo(m)<=u:a=m
   else:b=m
  l,r=self.range(a);assert l<=u<r
  return a,l,r
def banks(pi,M,alpha):return tuple(CDF(M,alpha)for _ in range(max(pi)+1))
def partition(scope,contexts):return (0,)*contexts if scope==0 else tuple(range(contexts))
def encode(x,ctx,M,scope,contexts,alpha=1):
 if scope not in (0,1)or len(x)!=len(ctx)or not all(0<=j<contexts for j in ctx):raise ValueError("scope")
 pi=partition(scope,contexts);B=banks(pi,M,alpha);lo=Z;hi=O;L=Counter()
 for f,j in zip(x,ctx):
  b=B[pi[j]];p,q=b.range(f);d=hi-lo;lo,hi=lo+d*p,lo+d*q;b.observe(f)
 # Shortest dyadic cylinder contained in the final arithmetic range,
 # actual prefix length. Search by exact integer division, no float.
 n=0
 while True:
  a=lo*(1<<n);k=(a.numerator+a.denominator-1)//a.denominator
  if F(k+1,1<<n)<=hi:break
  n+=1
 z=k<<((-n)%8);v=z.to_bytes((n+7)//8,"big")
 wire=b"SDP1"+bytes([scope])+vint(n)+v
 for b in B:L.update(b.log)
 return wire,hi-lo,n,dict(L,actual_count_keys=sum(len(b.count)for b in B))
def decode(w,ctx,M,contexts,alpha=1):
 if w[:4]!=b"SDP1"or len(w)<6 or w[4]not in (0,1):raise ValueError("wire")
 scope=w[4];n,i=vi(w,5);v=w[i:]
 if len(v)!=(n+7)//8:raise ValueError("payload")
 x=int.from_bytes(v,"big");pad=(-n)%8
 if x&( (1<<pad)-1):raise ValueError("padding")
 k=x>>pad;u=F(2*k+1,1<<(n+1));pi=partition(scope,contexts);B=banks(pi,M,alpha);R=[];L=Counter()
 for j in ctx:
  b=B[pi[j]];f,lo,hi=b.find(u);u=(u-lo)/(hi-lo);b.observe(f);R.append(f)
 for b in B:L.update(b.log)
 return tuple(R),dict(L)
def control():
 M=1<<32;ctx=tuple(i//25 for i in range(100));x=(0x9e3779b9,)*100;out={}
 from time import perf_counter
 for s in (0,1):
  t=perf_counter();w,p,n,L=encode(x,ctx,M,s,4);q,J=decode(w,ctx,M,4);assert q==x
  # Verify actual code law vs independent analytic rising-factor.
  h=F(1,M)
  a=rising(h,100)/rising(O,100)if s==0 else (rising(h,25)/rising(O,25))**4
  assert p==a
  r=F(1,1<<n);assert r<=p and p<=4*r
  out["shared"if s==0 else"independent"]=dict(actual_prefix_bits=n,actual_wire_bytes=len(w),actual_header_bytes=len(w)-(n+7)//8,wire_hex=w.hex(),ideal_bits=log2(p.denominator)-log2(p.numerator),runtime_work=L,decode_work=J,seconds=perf_counter()-t)
 return out
