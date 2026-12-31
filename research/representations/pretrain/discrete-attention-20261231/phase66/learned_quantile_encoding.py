"""Learn an unknown monotone empirical-distribution reducer as a sparse
convex combination of learned quantile features + learned bias. No
named reducers, supplied arithmetic, rank positions or coefficients.
Exact rational feasibility and finite observed feature quotient.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import floor,ceil
from itertools import combinations_with_replacement
from time import perf_counter
from raw_lexical_odds import put,get

def zig(x):return 2*x if x>=0 else -2*x-1
def zag(x):return x//2 if x%2==0 else -(x//2)-1
def fracwire(x):return put(zig(x.numerator))+put(x.denominator)
def readfrac(w,p):a,p=get(w,p);b,p=get(w,p);return F(zag(a),b),p

def simplest(lo,hi,lc=False,hc=False):
 # The mediant lies strictly between distinct rationals, so denominator
 # search never requires a guessed cap. Pick shortest wire among the
 # minimum-denominator witnesses/eligible endpoints, not global fee claim.
 if lo>hi or lo==hi and not(lc and hc):return None
 if lo==hi:return lo
 R=[]
 for d in range(1,lo.denominator+hi.denominator+1):
  a=ceil(lo*d)if lc else floor(lo*d)+1;b=floor(hi*d)if hc else ceil(hi*d)-1
  if a<=b:
   n=min(max(0,a),b);R.append(F(n,d));break
 if lc:R.append(lo)
 if hc:R.append(hi)
 return min(R,key=lambda q:(len(fracwire(q)),abs(q),q))

def quantile(n,p,upper):
 if not n or not sum(n):raise ValueError('nonempty empirical distribution')
 a=0;t=sum(n);last=max(i for i,x in enumerate(n)if x)
 for i,x in enumerate(n):
  a+=x
  if x and (a*p.denominator>p.numerator*t if upper else a*p.denominator>=p.numerator*t):return i
 return last
@dataclass(frozen=True)
class Feature:
 p:F
 upper:bool
 def wire(self):return bytes([int(self.upper)])+fracwire(self.p)
 def value(self,n):return quantile(n,self.p,self.upper)
@dataclass(frozen=True)
class Model:
 C:int
 a:Feature
 b:Feature
 w:F
 bias:F
 def wire(self):return b'NQE1'+put(self.C)+self.a.wire()+self.b.wire()+fracwire(self.w)+fracwire(self.bias)
 @classmethod
 def read(cls,z):
  assert z[:4]==b'NQE1';C,k=get(z,4);A=[]
  for j in range(2):u=z[k];p,k=readfrac(z,k+1);assert u in(0,1)and 0<=p<=1;A.append(Feature(p,bool(u)))
  x,k=readfrac(z,k);b,k=readfrac(z,k);m=cls(C,*A,x,b);assert C>0 and 0<=x<=1 and k==len(z)and m.wire()==z;return m
 def predict(self,n):
  x=self.a.value(n);y=self.b.value(n);v=floor(self.w*x+(1-self.w)*y+self.bias);return min(self.C-1,max(0,v))

def feature_menu(profiles):
 P={F(0),F(1)}
 for n in profiles:
  a=0;t=sum(n)
  for x in n:a+=x;P.add(F(a,t))
 Q=sorted(P);Q=sorted(P|{simplest(a,b)for a,b in zip(Q,Q[1:])});D={}
 for p in Q:
  for u in (False,True):
   m=Feature(p,u);v=tuple(m.value(n)for n in profiles)
   if v not in D or (len(m.wire()),m.wire())<(len(D[v].wire()),D[v].wire()):D[v]=m
 return tuple((M,v)for v,M in sorted(D.items(),key=lambda q:(len(q[1].wire()),q[1].wire())))

def fit_pair(C,A,B,x,y,T):
 # Exact feasible weight interval: for every lower affine bound on b,
 # it is strictly below every upper affine bound. Group by slope.
 L={};U={}
 for u,v,t in zip(x,y,T):
  d=u-v;r=t-v;L[d]=max(r,L.get(d,r));U[d]=min(r+1,U.get(d,r+1))
 lo=F(0);hi=F(1);lc=hc=True
 for d,a in L.items():
  for e,b in U.items():
   c=e-d;r=b-a
   if not c:
    if r<=0:return None
    continue
   q=F(r,c)
   if c>0:
    if q<=hi:hi=q;hc=False
   elif q>=lo:lo=q;lc=False
   if lo>hi or lo==hi and not(lc and hc):return None
 w=simplest(lo,hi,lc,hc)
 if w is None:return None
 # Prefer an unbiased map when possible, but still exact and code-paid.
 # Additional endpoints and simplest interval witness are a finite source
 # proposal, no exhaustive minimization over all rational programs.
 S={w}
 if lc:S.add(lo)
 if hc:S.add(hi)
 lo0=max(lo,F(0));hi0=min(hi,F(1))
 for d in L:
  if d:
   for q in (F(L[d],d),F(U[d],d)):
    if (q>lo or lc and q==lo)and(q<hi or hc and q==hi):S.add(q)
 # Also one interior point per adjacent bound where zero-bias feasibility
 # can change; no hard-coded midpoint coefficient.
 Z=sorted(S|{lo,hi});S.update(simplest(a,b)for a,b in zip(Z,Z[1:])if a<b)
 out=[]
 for w in S:
  if not(0<=w<=1):continue
  a=max(F(z)-d*w for d,z in L.items());b=min(F(z)-d*w for d,z in U.items())
  if not a<b:continue
  z=F(0)if a<=0<b else simplest(a,b,True,False)
  if z is None:continue
  M=Model(C,A,B,w,z);out.append(M)
 return min(out,key=lambda q:(len(q.wire()),q.wire()),default=None)

def learn(C,rows,deadline=float('inf')):
 rows=tuple(rows);P=[n for n,y in rows];Y=[y for n,y in rows];F0=feature_menu(P);out=[];checks=0;t=perf_counter();status='complete offered pair menu'
 for (A,x),(B,y)in combinations_with_replacement(F0,2):
  if perf_counter()>=deadline:status='unresolved deadline';break
  m=fit_pair(C,A,B,x,y,Y);checks+=1
  if m is None:continue
  assert all(m.predict(n)==v for n,v in rows);assert Model.read(m.wire()).wire()==m.wire();out.append(m)
 out.sort(key=lambda m:(len(m.wire()),m.wire()));return out,dict(scope='all source distinct quantile feature pairs, exact convex affine floor feasibility; finite representative gauges, not all rational code optimality',profiles=len(rows),features=len(F0),checks=checks,feasible=len(out),status=status,seconds=perf_counter()-t)

if __name__=='__main__':
 # Independent tiny opaque ordinal profiles; verify any returned program
 # obeys all evidence; not specific median or source task labels.
 from itertools import product
 R=[]
 for p in product(range(3),repeat=4):
  if not sum(p):continue
  # Chosen mathematical control: lower third-quantile, unknown to fitter.
  R.append((p,quantile(p,F(1,3),False)))
 M,j=learn(4,R);assert M and all(M[0].predict(x)==y for x,y in R);print('PASS exact ordinal feature controls',j,len(M[0].wire()))
