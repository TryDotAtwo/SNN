"""Exact prefix/suffix polynomial consistency compiler. All valid
thresholds for a projection/degree pair are one interval; no replay
at every cut. Source only, arbitrary finite rational observations."""
from fractions import Fraction as F
from itertools import product
from collections import defaultdict
from math import floor,ceil
from time import perf_counter
from dm_math_phase69_polynomial import Poly,Split,powers,row,fit_poly

def simplest(lo,hi,lc=False,hc=True):
 if lo>hi or lo==hi and not(lc and hc):return None
 if lo==hi:return lo
 if lo<=0<=hi and (lo<0 or lc)and(hi>0 or hc):return F(0)
 if hi<0 or hi==0 and not hc:return -simplest(-hi,-lo,hc,lc)
 # positive interval, test integer boundary; otherwise recursively invert
 # common continued-fraction tail. Endpoints at zero open handled by
 # choosing reciprocal integer ceiling, no linear denominator scan.
 a=ceil(lo)if lc else floor(lo)+1;b=floor(hi)if hc else ceil(hi)-1
 if a<=b:return F(a)
 n=floor(lo);x=lo-n;y=hi-n
 if x==0:
  z=F(ceil(1/y)if hc else floor(1/y)+1);return F(n)+1/z
 q=simplest(1/y,1/x,hc,lc);return F(n)+1/q

class Basis:
 def __init__(self,D):self.E=powers(D);self.A={};self.bad=False;self.work=0
 def put(self,x,y,z):
  q=list(row(x,y,self.E))+[z];self.work+=1
  for i,v in sorted(self.A.items()):
   if q[i]:a=q[i];q=[x-a*y for x,y in zip(q,v)]
  if not any(q[:-1]):
   if q[-1]:self.bad=True
   return not self.bad
  i=next(i for i,x in enumerate(q[:-1])if x);a=q[i];q=[x/a for x in q]
  for j,v in list(self.A.items()):
   if v[i]:a=v[i];self.A[j]=[x-a*y for x,y in zip(v,q)]
  self.A[i]=q;return True
 def model(self):
  if len(self.A)!=len(self.E):return None
  return Poly(tuple((a,b,self.A[i][-1])for i,(a,b)in enumerate(self.E)if self.A[i][-1]))
def scan(V,G,D,reverse=False):
 B=Basis(D);first=None;last=0;M=None;idx=range(len(V)-1,-1,-1)if reverse else range(len(V))
 for j in idx:
  for x,y,z in G[V[j]]:
   if not B.put(x,y,z):break
  if B.bad:break
  last+=1
  if first is None and B.model()is not None:first=last;M=B.model()
 return first,last,M,B.work

def fit(R,deadline,max_degree=2):
 best=None;stats=dict(scope='all contiguous projection cuts via exact monotone prefix/suffix consistency, degree tiers',directions=0,scans=0,row_work=0,offered=0)
 for a,b in product((-1,0,1),repeat=2):
  if not(a or b):continue
  if perf_counter()>=deadline:break
  G=defaultdict(list)
  for x,y,z in R:G[a*x+b*y].append((x,y,z))
  V=sorted(G);n=len(V);stats['directions']+=1
  if n<2:continue
  L=[];H=[]
  for D in range(max_degree+1):
   l=scan(V,G,D);h=scan(V,G,D,True);L.append(l);H.append(h);stats['scans']+=2;stats['row_work']+=l[3]+h[3]
  for d,l in enumerate(L):
   if l[0]is None:continue
   for e,h in enumerate(H):
    if h[0]is None:continue
    lo=max(1,l[0],n-h[1]);hi=min(n-1,l[1],n-h[0])
    if lo>hi:continue
    q=simplest(V[lo-1],V[hi],False,True);assert V[lo-1]<q<=V[hi];M=Split(a,b,q,l[2],h[2]);assert all(M.predict(x,y)==z for x,y,z in R);stats['offered']+=1;t=(len(M.wire()),M.wire(),M)
    if best is None or t[:2]<best[:2]:best=t
 stats['status']='exact split polynomial'if best else'unresolved';stats['complete']=perf_counter()<deadline;return (best[-1]if best else None),stats
if __name__=='__main__':
 R=[(F(x),F(y),F(abs(x-y)))for x in range(-3,4)for y in range(-3,4)];M,j=fit(R,perf_counter()+5);assert M and all(M.predict(x,y)==z for x,y,z in R);print('PASS exact cut compiler',j)
