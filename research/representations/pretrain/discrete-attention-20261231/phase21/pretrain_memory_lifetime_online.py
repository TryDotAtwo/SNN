"""Fixed-capacity causal retention and optional counterfactual audit. No future reward or full cache
is an argument of these deployed methods. Finite metadata of policy and shared base charged separately.
"""
import math,random
from fractions import Fraction as F
class Reservoir:
 def __init__(self,K,draw=None):
  if not isinstance(K,int) or K<0:raise ValueError('K')
  self.K=K;self.draw=random.randrange if draw is None else draw;self.rows=[None]*K;self.n=0
 def put(self,key,value,eligible=True):
  # Invalidate even when the new value is ineligible or skipped. Leave logical tombstones;
  # reclaiming them early would bias the design.
  for i,s in enumerate(self.rows):
   if s is not None and s[0]==key:self.rows[i]=None
  if not eligible:return
  self.n+=1
  if not self.K:return
  i=self.n-1 if self.n<=self.K else self.draw(self.n)
  if i<self.K:self.rows[i]=(key,value,self.n)
 def get(self,key):
  for s in self.rows:
   if s is not None and s[0]==key:return s[1],s[2],F(min(self.K,self.n),self.n)
  return None
def pair_prob(K,i,ni,j,nj):
 # Inputs are eligible birth serials and eligible write counts at the respective read times.
 if not (1<=i<=ni<=nj and 1<=j<=nj) or K<0:raise ValueError('order')
 if K==0:return F(0)
 pi=F(min(K,ni),ni);pj=F(min(K,nj),nj)
 if i==j:return pj
 if j>ni:return pi*pj
 ki=min(K,ni);return F(ki*(ki-1),ni*(ni-1))*pj/pi
class Bandit:
 """EXP3 (Auer et al.), one complete feasible policy per natural reset, no missing arm labels.
 Outcome = declared whole episode cost in [lo,hi], including charged conversion/restart if relevant.
 """
 def __init__(self,m,t,lo,hi,rng):
  if not (m>=1 and t>=1 and hi>lo):raise ValueError('declared bounds')
  self.m=m;self.t=t;self.lo=lo;self.hi=hi;self.rng=rng
  self.gamma=min(1.,math.sqrt(m*math.log(m)/((math.e-1)*t))) if m>1 else 0.
  self.L=[0.]*m;self.pending=None;self.count=0
 def choose(self):
  if self.pending is not None or self.count>=self.t:raise ValueError('episode protocol')
  m=self.m;g=self.gamma;hi=max(self.L);q=[math.exp(x-hi) for x in self.L];z=math.fsum(q)
  p=[(1-g)*v/z+g/m for v in q];u=self.rng.random();a=m-1
  for i,v in enumerate(p):
   u-=v
   if u<0:a=i;break
  self.pending=(a,p[a]);return a
 def update_cost(self,observed_cost):
  if self.pending is None:raise ValueError('no chosen policy')
  if not self.lo<=observed_cost<=self.hi:raise ValueError('cost not in declared range: refuse rather than clip')
  a,p=self.pending;g=(self.hi-observed_cost)/(self.hi-self.lo)
  self.L[a]+=self.gamma*g/(self.m*p);self.count+=1;self.pending=None
 def bound(self):
  return 0. if self.m==1 else (self.hi-self.lo)*min(self.t,2*math.sqrt((math.e-1)*self.t*self.m*math.log(self.m)))
def checks():
 import itertools
 # Exhaust all Algorithm-R draws for a finite overwrite/miss workload, not approximate Monte Carlo.
 events=[('A','first'),('B','b'),('A','replacement'),('C','c'),('B','new'),('D','d')]
 pc=htc=0
 for K in (1,2,3):
  stats={};total=F(0);sq=F(0);m=0
  lo=K+1;choices=list(itertools.product(*(range(n) for n in range(lo,len(events)+1))))
  pr=F(1,len(choices))
  for path in choices:
   it=iter(path);R=Reservoir(K,lambda n:next(it));elig={};flags=[];zs=F(0)
   for n,(key,val) in enumerate(events,1):
    R.put(key,val);elig[key]=n
    for x,b in elig.items():
     i=(b,n);g=F(2*b-n,1+b);z=R.get(x)
     if z:
      assert z[0]==events[b-1][1] and z[1]==b
      v=z[2];assert v==F(min(K,n),n);zs+=g/v
     flags.append((i,z is not None,g))
   if not m:
    census=sum(g for i,b,g in flags);ix=[i for i,b,g in flags];weights=[g for i,b,g in flags]
   total+=pr*zs;sq+=pr*zs*zs;m+=1
   for a,(i,h,g) in enumerate(flags):
    for b,(j,t,r) in enumerate(flags[a:],a):
     if h and t:stats[a,b]=stats.get((a,b),0)+pr
  assert total==census;V=F(0)
  for a,(i,n) in enumerate(ix):
   for b,(j,m) in enumerate(ix[a:],a):
    pi=F(min(K,n),n);pj=F(min(K,m),m);pair=pair_prob(K,i,n,j,m);assert stats.get((a,b),0)==pair;pc+=1
    V+=(1 if a==b else 2)*weights[a]*weights[b]*(pair/(pi*pj)-1)
  assert sq-total*total==V;htc+=1
 # A new ineligible write to a currently held key must kill stale content.
 R=Reservoir(2);R.put(8,4);R.put(8,None,False);assert R.get(8) is None and R.n==1
 b=Bandit(3,5,0.,1.,random.Random(3))
 for t in range(5):a=b.choose();b.update_cost((0.,.5,1.)[a])
 return dict(exact_joint_inclusion_cases=pc,unbiased_totals_and_variances=htc,bandit_feedback_episodes=b.count,invalidated_old_read=True)
if __name__=='__main__':print(checks())
