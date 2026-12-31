"""Unbounded total Q-only subcritical expression grammar, exact raw complete
AND prefix observer without enumerating unobserved arbitrarily large trees.
Each internal computed value renders one nonempty mandatory STOP-launch atom.
Constructed controls only.
"""
from fractions import Fraction as F
from collections import defaultdict,Counter
from qonly_chart import STOP,valid_row,norm
from qonly_stop_launch import Direct
class TotalGrammar:
 def __init__(self,leaves,ops,apply,render,branch):
  self.L=norm(leaves);self.O=norm(ops);self.apply=apply;self.render=render;self.p=F(branch);assert 0<=self.p<F(1,2)
  self.l=1-self.p;self.cache={}
 def choices(self,a,b):
  # Selection probabilities normalized over locally valid renderable outputs
  # using only semantic child values, never any observed answer. The caller
  # must guarantee a nonempty set for EVERY reachable pair (total grammar).
  k=(a,b)
  if k not in self.cache:
   D=defaultdict(F)
   for o,w in self.O.items():
    v=self.apply(o,a,b)
    if v is not None:
     s=self.render(v)
     if s is not None:
      assert isinstance(s,bytes)and s;D[v,s]+=w
   self.cache[k]=norm(D)
  return self.cache[k]
class StopObservation:
 def __init__(self,raw,bg,initial=b''):
  self.raw=bytes(raw);self.n=len(raw);self.R=[valid_row(bg(initial+self.raw[:i]))for i in range(self.n+1)]
  self.b=[r.get(x,F(0))for x,r in zip(self.raw,self.R)];self.t=[r[STOP]for r in self.R]
  self.tail=[F(1)]*(self.n+1);self.K={};self.H={}
  for i in range(self.n-1,-1,-1):self.tail[i]=self.b[i]*self.tail[i+1]
 def atom(self,s):
  if s not in self.K:
   n=self.n;D=defaultdict(F);A=[F(0)]*(n+1)
   for k in range(n+1):
    g=F(1)
    for u in range(k,n+1):
     if u==n:A[k]+=g;break # not launched at end of observed prefix
     if self.raw.startswith(s,u):D[k,u+len(s)]+=g*self.t[u]
     elif n-u<len(s) and s.startswith(self.raw[u:]):A[k]+=g*self.t[u]
     g*=self.b[u]
     if not g:break
   self.K[s]=D;self.H[s]=A
  return self.K[s],self.H[s]
def chart(G,O):
 n=O.n;C=[[defaultdict(F)for _ in range(n+1)]for _ in range(n+1)]
 for i in range(n+1):
  for v,w in G.L.items():C[i][i][v]=G.l*w
 # Each completed internal node's mandatory last atom consumes a byte,
 # so both completed child intervals are strictly shorter than root.
 ops=0
 for length in range(1,n+1):
  for i in range(n-length+1):
   j=i+length
   for h in range(i,j):
    for k in range(h,j):
     for a,x in C[i][h].items():
      for b,y in C[h][k].items():
       for (v,s),w in G.choices(a,b).items():
        K,_=O.atom(s);z=K.get((k,j),F(0));ops+=1
        if z:C[i][j][v]+=G.p*x*y*w*z
 # A[i] = probability the unbounded sampled tree matches observed suffix
 # from i but is NOT complete at its end. Internal left absorption p A[i];
 # left leaf complete at i then right absorption p(1-p) A[i];
 # other completed left ends later => triangular; completed both children
 # then current root atom pending/partial contributes D[i].
 A=[F(0)]*(n+1)
 for i in range(n,-1,-1):
  z=G.p*sum((sum(C[i][h].values(),F(0))*A[h]for h in range(i+1,n+1)),F(0))
  for h in range(i,n+1):
   for k in range(h,n+1):
    for a,x in C[i][h].items():
     for b,y in C[h][k].items():
      for (v,s),w in G.choices(a,b).items():
       _,H=O.atom(s);z+=G.p*x*y*w*H[k]
  A[i]=z/G.l**2
 assert A[n]==G.p
 done=sum((sum(C[0][j].values(),F(0))*O.tail[j]for j in range(n+1)),F(0))
 stop=done*O.t[-1];prefix=done+A[0];assert 0<=stop<=prefix<=1
 return stop,prefix,dict(cells=sum(len(x)for R in C for x in R),semantic_pairs=len(G.cache),ops=ops,absorption=A[0])
def finite_plans(G,K):
 # Independent size-truncated program prior; exact lower mass, not
 # renormalized. Used only in constructed controls.
 A=[defaultdict(F)for _ in range(K+1)]
 for v,w in G.L.items():A[0][v,()]+=G.l*w
 for d in range(1,K+1):
  for l in range(d):
   r=d-1-l
   for (a,x),wx in A[l].items():
    for (b,y),wy in A[r].items():
     for (v,s),w in G.choices(a,b).items():A[d][v,x+y+(s,)]+=G.p*wx*wy*w
 R=defaultdict(F);M=[F(0)]
 for d,Z in enumerate(A):
  p=F(0)
  for (v,s),w in Z.items():R[s]+=w;p+=w
  M.append(M[-1]+p)
 return R,M
def selftest():
 import itertools
 abc=b'01'
 def B(h):
  return norm({48:1+(h[-1]if h else 0)%2,49:2,STOP:2})
 G=TotalGrammar({0:1,1:2},{0:1,1:1},lambda o,a,b:(a^b)if o==0 else(a&b),lambda v:bytes([48+v]),F(2,5))
 P,M=finite_plans(G,5);C=Counter()
 for n in range(4):
  for r in (bytes(x)for x in itertools.product(abc,repeat=n)):
   a,b,_=chart(G,StopObservation(r,B,b'Q'))
   # Complete raw <=n atoms; all larger finite truncated plans score0.
   ca=sum((w*Direct(s,B,b'Q').event(r,'stop')for s,w in P.items()),F(0))
   assert ca==a;C['complete_vs_finite']=C.get('complete_vs_finite',0)+1
   lower=sum((w*Direct(s,B,b'Q').event(r,'prefix')for s,w in P.items()),F(0))
   assert lower<=b<=lower+1-M[-1];C['prefix_tail_bounds']+=1
   assert b==a+sum(chart(G,StopObservation(r+bytes([x]),B,b'Q'))[1]for x in abc);C['exact_prefix_partitions']+=1
   if not r:assert b==1
 # Locally select only valid renderable division outcomes, not whole-tree
 # invalid fallback; add always total on these finite integer leaves.
 A=TotalGrammar({F(0):1,F(1):1},{0:1,1:2},lambda o,a,b:a+b if o==0 else a/b if b else None,lambda x:str(x.numerator).encode()if x.denominator==1 else None,F(1,3))
 H=lambda h:norm({**{x:1 for x in b'0123456789'},STOP:2})
 U,W=finite_plans(A,2)
 for r in (b'',b'0',b'12',b'21'):
  a,b,_=chart(A,StopObservation(r,H))
  assert a==sum((w*Direct(s,H).event(r,'stop')for s,w in U.items()),F(0));C['local_total_controls']+=1
  if not r:assert b==1
 return dict(C)
if __name__=='__main__':print(selftest())
