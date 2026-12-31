"""Exact integer sparse pointer marginal and duplicate-aware EM sufficient statistics.
No materialized zero matrices; computed denominators/limbs still count toward resource use."""
from math import gcd
from fractions import Fraction as F
from mention_pointer import matching
class IntPrior:
 def __init__(self,n,q,g,h):
  if not n>0 or not 1<=q<=256 or not 0<=g<=255 or not 0<=h<=255:raise ValueError('parameters')
  c=gcd(q,256);self.a=q//c;self.b=256//c;self.n=n
  self.S=n if self.a==self.b else (self.b**n-self.a**n)//(self.b-self.a)
  U=g*256;V=(256-g)*h;W=(256-g)*(256-h);l=gcd(gcd(U,V),W)
  self.U,self.V,self.W=U//l,V//l,W//l;self.D=self.U+self.V+self.W
 def r(self,j):return self.a**j*self.b**(self.n-1-j)
 def reset(self,row):return self.W*sum(row.values())+self.U*row.get(0,0)+self.V*row.get(self.n-1,0)
 def trans(self,i,k):return (self.W+self.U*(i==0)+self.V*(i==self.n-1))*self.r(k)+self.S*(self.U*(i>0 and i-1==k)+self.V*(i+1<self.n and i+1==k))
def score(I,cut,words,q,g,h,postings=None,stats=False):
 n=cut.n
 if not words:return F(1),None
 if not n:return F(0),None
 M=IntPrior(n,q,g,h);S=M.S;U,V,W=M.U,M.V,M.W;D=M.D;L=len(words);hist=[];den=1;row=None
 for token in words:
  c=None if row is None else M.reset(row)
  idx=matching(I,cut,token) if postings is None else postings(token)
  nxt={j:(M.r(j) if row is None else c*M.r(j)+S*(U*row.get(j+1,0)+V*row.get(j-1,0))) for j in idx}
  if not nxt:return F(0),None
  den*=S if row is None else S*D;row=nxt
  if stats:hist.append(row)
 tot=sum(row.values())
 if not stats or not tot:return F(tot,den),None
 last={j:1 for j in row};Gs=Hs=Zs=R0=R1=0
 # beta multiplier at row t excludes already observed emission. At matching layer all prefix × edge ×
 # suffix masses use SAME full denom and tot numerator.
 for i in range(L-2,-1,-1):
  prev=hist[i];m=sum(M.r(k)*b for k,b in last.items());mr=sum(k*M.r(k)*b for k,b in last.items())
  ga=S*sum(a*last.get(j-1,0) for j,a in prev.items() if j>0)
  ha=S*sum(a*last.get(j+1,0) for j,a in prev.items() if j+1<n)
  Gs+=U*(ga+prev.get(0,0)*m);Hs+=V*(ha+prev.get(n-1,0)*m);Zs+=W*sum(prev.values())*m
  reset=M.reset(prev);R0+=reset*m;R1+=reset*mr
  last={j:(W+U*(j==0)+V*(j==n-1))*m+S*(U*last.get(j-1,0)+V*last.get(j+1,0)) for j in prev}
 start=sum(a*last[j] for j,a in hist[0].items());assert start==tot and Gs+Hs+Zs==(L-1)*tot
 R0+=tot;R1+=sum(j*a*last[j] for j,a in hist[0].items())
 return F(tot,den),tuple(F(v,tot) for v in (Gs,Hs,Zs,R0,R1))
