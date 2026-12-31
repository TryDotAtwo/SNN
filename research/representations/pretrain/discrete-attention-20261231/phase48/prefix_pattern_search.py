"""Resource-aware source skeleton generation with rigorous local paid bound."""
from latent_macro_grammar import srcwire,patterns,literal_wire
from affine_address_template import uv
from collections import defaultdict
from itertools import count
import heapq,time,json

class Search:
 def __init__(self,L,deadline=None):
  self.L=dict(L);self.x=tuple(sorted(L));self.cost=[len(literal_wire(x,L[x]))for x in self.x]
  self.deadline=deadline;self.expanded=0;self.pruned=0;self.offered=0;self.complete=False;self.peak_queue=0
 def bound(self,P,S):
  n=len(S);return sum(self.cost[i]for i in S)+len(uv(len(self.L)))-len(uv(len(self.L)-n))-len(srcwire(P))-1
 def generate(self):
  serial=count();H=[]
  def push(P,S):
   if not S:return
   b=self.bound(P,S)
   if b<=0:self.pruned+=1;return
   heapq.heappush(H,(-b,next(serial),P,S));self.peak_queue=max(self.peak_queue,len(H))
  push((),{i:{0:((),())}for i in range(len(self.x))})
  while H:
   if self.deadline is not None and time.perf_counter()>=self.deadline:return
   _,_,P,S=heapq.heappop(H);self.expanded+=1;arity=sum(k for k,v in P)
   C={self.x[i]:V[len(self.x[i])]for i,V in S.items()if len(self.x[i]) in V}
   if arity and len(P)>=2 and C:
    # Only completed rows can be removed, actual local bound.
    n=len(C);upper=sum(len(literal_wire(x,self.L[x]))for x in C)+len(uv(len(self.L)))-len(uv(len(self.L)-n))-len(srcwire(P))-1
    if upper>0:self.offered+=1;yield P,C,upper
   A=defaultdict(dict);B={}
   def put(D,i,j,q):
    E=D.setdefault(i,{})
    if j not in E or q<E[j]:E[j]=q
   # A cursor path representative is enough for support: no variable
   # equality constraints or content-dependent future moves.
   for i,V in S.items():
    x=self.x[i];n=len(x)
    for j,(C,O)in V.items():
     if j==n:continue
     put(A[x[j]],i,j+1,(C,O))
     for h in range(j+1,n+1):
      if not P and j==0 and h==n:continue
      put(B,i,h,(C+(x[j:h],),O+(j,)))
   for t,D in sorted(A.items()):push(P+((0,t),),D)
   push(P+((1,arity),),B)
  self.complete=True

def selftest():
 from itertools import product
 keys=[('a',),('b','b'),('c','c','c')];L={}
 for a,b in product(keys,repeat=2):
  x=a+('op',)+b;y=('out',)*6;L[x]=y
 full=defaultdict(dict)
 for x in L:
  for P,C,O in patterns(x):full[P].setdefault(x,(C,O))
 expected={}
 for P,S in full.items():
  n=len(S);u=sum(len(literal_wire(x,L[x]))for x in S)+len(uv(len(L)))-len(uv(len(L)-n))-len(srcwire(P))-1
  if u>0:expected[P]=set(S)
 q=Search(L);actual={P:set(S)for P,S,b in q.generate()}
 assert q.complete and actual==expected
 return dict(full_patterns=len(full),positive_paid_bound=len(expected),prefix_expanded=q.expanded,pruned=q.pruned,peak_queue=q.peak_queue,exact_support=True)
if __name__=='__main__':print(json.dumps(selftest()))
