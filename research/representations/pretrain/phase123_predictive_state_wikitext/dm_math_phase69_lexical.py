"""Source-only code-aware classifier of learned operations from anonymous
lexical template gaps. Every literal substring considered, no operation
words supplied. Finite offered partition exact DP when completed."""
from dataclasses import dataclass
from collections import Counter
from time import perf_counter
from functools import lru_cache
from raw_lexical_odds import put,get
from raw_record_schema import field,readfield
@dataclass(frozen=True)
class Leaf:
 op:int
 def wire(self):return b'\x00'+put(self.op)
 def pred(self,t):return self.op
@dataclass(frozen=True)
class Node:
 gap:int
 key:bytes
 no:object
 yes:object
 def wire(self):return b'\x01'+put(self.gap)+field(self.key)+self.no.wire()+self.yes.wire()
 def pred(self,t):return (self.yes if self.key in t[self.gap]else self.no).pred(t)
def read(z,p=0):
 k=z[p];p+=1
 if not k:i,p=get(z,p);return Leaf(i),p
 assert k==1;i,p=get(z,p);x,p=readfield(z,p);assert x;a,p=read(z,p);b,p=read(z,p);return Node(i,x,a,b),p

def fit(T,Y,deadline):
 n=len(T);A=(1<<n)-1;classes={}
 for i,y in enumerate(Y):classes[y]=classes.get(y,0)|(1<<i)
 F={}
 for i,t in enumerate(T):
  for j,x in enumerate(t):
   for a in range(len(x)):
    for b in range(a+1,len(x)+1):F[j,x[a:b]]=F.get((j,x[a:b]),0)|(1<<i)
 # Exact observed partition equivalence; retain cheapest physical node
 # selector. Unseen lexical extrapolation not certified by equivalence.
 S={}
 for (j,x),m in F.items():
  if not 0<m<A:continue
  z=put(j)+field(x);k=(len(z),z)
  if m not in S or k<S[m][0]:S[m]=(k,j,x)
 V=tuple((m,j,x,k[0]+1)for m,(k,j,x)in sorted(S.items(),key=lambda q:q[1][0]));checks=0;memo={};t=perf_counter()
 def pure(s):return next((k for k,m in classes.items()if s&~m==0),None)
 def lower(s):
  y=[k for k,m in classes.items()if s&m];return sum(len(Leaf(k).wire())for k in y)+max(0,len(y)-1)*(min(z[3]for z in V)if V else 0)
 def greedy(s):
  k=pure(s)
  if k is not None:return Leaf(k)
  def gain(m):
   a=s&m;b=s&~m
   return min(sum((a&x).bit_count()>0 for x in classes.values()),sum((b&x).bit_count()>0 for x in classes.values()))
  _,j,x,_=max((z for z in V if s&z[0]and s&~z[0]),key=lambda z:(-gain(z[0]),-(z[3]),-abs((s&z[0]).bit_count()-(s&~z[0]).bit_count())))
  m=next(z[0]for z in V if z[1:3]==(j,x));return Node(j,x,greedy(s&~m),greedy(s&m))
 class Stop(Exception):pass
 def solve(s):
  nonlocal checks
  if perf_counter()>=deadline:raise Stop
  if s in memo:return memo[s]
  k=pure(s)
  if k is not None:return Leaf(k)
  best=greedy(s);cost=len(best.wire());W={}
  for m,j,x,fee in V:
   a=s&~m;b=s&m
   if not a or not b:continue
   k=(a,b);z=(fee,j,x)
   if k not in W or z<W[k]:W[k]=z
  Q=sorted((fee+lower(a)+lower(b),fee,j,x,a,b)for (a,b),(fee,j,x)in W.items())
  for low,fee,j,x,a,b in Q:
   checks+=1
   if low>=cost:continue
   U=solve(a)
   if fee+len(U.wire())+lower(b)>=cost:continue
   Y=solve(b);M=Node(j,x,U,Y);q=len(M.wire())
   if q<cost:best=M;cost=q
  memo[s]=best;return best
 best=greedy(A);status='complete offered partition DP'
 try:best=solve(A)
 except Stop:status='unresolved deadline, retained greedy exact classifier'
 assert all(best.pred(t)==y for t,y in zip(T,Y));return best,dict(scope='all observed literal substring partitions, minimum physical tree within completed menu; not unseen semantics',features=len(F),partitions=len(V),checks=checks,states=len(memo),bytes=len(best.wire()),lower=lower(A),status=status,seconds=perf_counter()-t)
