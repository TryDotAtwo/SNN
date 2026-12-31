"""Exact first-read transfer for shared discrete stochastic transition edits."""
from fractions import Fraction as Q
from collections import defaultdict,Counter
from dataclasses import dataclass
from random import Random
import heapq,time,json
@dataclass
class Ledger:
 local:int=0
 reads:int=0
 coeff_mult:int=0
 hit_steps:int=0
 kernel_records:int=0
 kernel_coeffs:int=0
class Model:
 def __init__(self,T,S,w,step,end):self.T,self.S,self.w,self.step,self.end=T,S,tuple(w),step,tuple(map(Q,end))
 def local(self,t,s,J,L):
  K=set()
  def rd(k):K.add(k);L.reads+=1;return J[k]if k in J else self.w[k]
  p,c=self.step(t,s,rd);L.local+=1;p={int(y):Q(a)for y,a in p.items()if a};c=Q(c)
  assert all(a>0 and 0<=y<self.S for y,a in p.items())and sum(p.values())==1
  return p,c,K
 def direct(self,s,J,L):
  M={s:Q(1)};cost=Q(0)
  for t in range(self.T):
   N=defaultdict(Q)
   for s,a in M.items():
    p,c,K=self.local(t,s,J,L);cost+=a*c
    for y,b in p.items():N[y]+=a*b;L.coeff_mult+=1
   M=N
  return cost+sum(a*self.end[s]for s,a in M.items())
class Base:
 def __init__(self,M,L):
  self.M=M;self.B={};self.V={(M.T,s):v for s,v in enumerate(M.end)};self.L=L
 def local(self,x):
  if x not in self.B:self.B[x]=self.M.local(*x,{},self.L)
  return self.B[x]
 def value(self,x):
  # Backward expectation computed lazily from reachable states. Iterative DAG
  # stack avoids assumed recursion depth for long sequences.
  stack=[(x,False)]
  while stack:
   y,ready=stack.pop()
   if y in self.V:continue
   t,s=y;p,c,K=self.local(y)
   if not ready:
    stack.append((y,True));stack.extend(((t+1,z),False)for z in p if (t+1,z)not in self.V)
   else:
    self.V[y]=c+sum(a*self.V[t+1,z]for z,a in p.items());self.L.coeff_mult+=len(p)
  return self.V[x]
class Hits:
 def __init__(self,B,J,L):self.B=B;self.J=frozenset(J);self.L=L;self.H={}
 def kernel(self,x):
  stack=[(x,False)]
  while stack:
   y,ready=stack.pop()
   if y in self.H:continue
   t,s=y
   if t==self.B.M.T:H={}
   else:
    p,c,K=self.B.local(y)
    if K & self.J:H={y:Q(1)}
    elif not ready:
     stack.append((y,True));stack.extend(((t+1,z),False)for z in p if(t+1,z)not in self.H);continue
    else:
     H=defaultdict(Q)
     for z,a in p.items():
      h=self.H[t+1,z]
      for u,b in h.items():H[u]+=a*b;self.L.coeff_mult+=1
     H=dict(H)
   assert sum(H.values())<=1;self.H[y]=H;self.L.kernel_records+=1;self.L.kernel_coeffs+=len(H)
  return self.H[x]
 def delta(self,s,J,L):
  assert frozenset(J)==self.J
  w={};queue=[]
  def add(x,p):
   if x not in w:heapq.heappush(queue,x);w[x]=p
   else:w[x]+=p
  for x,p in self.kernel((0,s)).items():add(x,p)
  d=Q(0)
  while queue:
   x=heapq.heappop(queue);a=w.pop(x);t,s=x;p,c,K=self.B.local(x);q,e,R=self.B.M.local(t,s,J,L);L.hit_steps+=1
   d+=a*(e-c+sum(b*self.B.value((t+1,z))for z,b in q.items())-sum(b*self.B.value((t+1,z))for z,b in p.items()));L.coeff_mult+=len(p)+len(q)+1
   for z,b in q.items():
    for u,h in self.kernel((t+1,z)).items():add(u,a*b*h);L.coeff_mult+=2
  return d

def make(seed,T,S,K):
 R=Random(seed);w=[R.randrange(4)for k in range(K)];tape=[tuple(R.randrange(K)for _ in range(3))for t in range(T)];end=[R.randrange(-3,4)for _ in range(S)]
 def step(t,s,r):
  i,j,k=tape[t];a=r((i+s)%K);b=r((j+a)%K)if a%2 else r((k+s)%K);c=r((k+b+a)%K) if (a+b+s)%3==1 else 0
  u=(s+a+b+1)%S;v=(s+a*c+t)%S;n=1+(a+b)%4;P=defaultdict(Q);P[u]+=Q(n,4);P[v]+=1-Q(n,4)
  return dict(P),Q((a-c)*(b+1),4)
 return Model(T,S,w,step,end)
def test():
 t=time.perf_counter();R=Random(3181);n=0;rows=[]
 for T in (1,3,7,14):
  for S in (1,3,8):
   for K in (1,5,19):
    M=make(R.randrange(1<<32),T,S,K);s=R.randrange(S);l=Ledger();d=Ledger();b=Base(M,l);cost=M.direct(s,{},d);groups={frozenset([k]) for k in range(K)}|{frozenset(R.sample(range(K),min(K,3)))for _ in range(K)}
    for J in groups:
     H=Hits(b,J,l)
     for a in range(4):
      E={k:a if len(J)==1 else R.randrange(4)for k in J};assert H.delta(s,E,l)==M.direct(s,E,d)-cost;n+=1
    rows.append(dict(T=T,S=S,K=K,base_and_hit_local=l.local,direct_local=d.local,kernel_records=l.kernel_records,kernel_coeffs=l.kernel_coeffs,exact_hit_steps=l.hit_steps,native_coefficient_mult=l.coeff_mult,direct_coefficient_mult=d.coeff_mult))
 res=dict(exact_expected_deltas=n,seconds=time.perf_counter()-t,rows=rows,scope='manufactured exact rational stochastic transition, no GPU, coefficient counts not runtime')
 open('stochastic_dynamic_read_check.json','w').write(json.dumps(res,indent=2));print({k:v for k,v in res.items()if k!='rows'});print(rows[-1])
if __name__=='__main__':test()
