"""Independent exact finite trie and dual pricing controls, no actual corpus."""
import random,itertools,json,math
from fractions import Fraction as F
from collections import defaultdict
from operator_price import *
r=random.Random(617);A=(65,66);W=[bytes(v)for n in range(6)for v in itertools.product(A,repeat=n)]
trie=0;groups=0;dual=0;finite=0
for i in range(256):
 E=defaultdict(F)
 for j in range(r.randrange(1,35)):
  y=r.choice([x for x in W if len(x)<=4]);e=Event('prefix'if r.randrange(2)else'stop',y);E[e]+=F(r.randrange(-7,8),r.randrange(1,5))
 b=max(value(y,E)for y in W);a=min(value(y,E)for y in W)
 z,y,n=event_extreme(E,A);q,x,m=event_extreme(E,A,False);assert(z,q)==(b,a)and value(y,E)==z and value(x,E)==q;trie+=2
 R={(b'input',e):v for e,v in E.items()};R.update({(b'other',e):-v for e,v in E.items()});l,u,w,n=reward_extremes(R,A);assert l==a-b and u==b-a;groups+=1
 # Random actual finite deterministic menu with known private costs.
 G=[Candidate(y,F(r.randrange(5)),lambda x,e,y=y:F(e.contains(y)))for y in r.sample(W,12)]
 v=finite_price(G,R,2,12,F(1,7),A);T=[evaluate_reward(R,c.mass,c.fee,2,12,F(1,7))[0]for c in G];assert v['certified']and v['upper']==max(T);finite+=1
 # Interval score fallback must not overclaim actual maximum.
 H=[Candidate(c.name,c.fee,lambda x,e:(F(0),F(1)),c.mass)for c in G]
 v=finite_price(H,R,2,12,F(1,7),A);assert v['lower']<=max(T)<=v['upper']
# Actual price identifies missing deterministic operator.
x=b'context';evA=Event('stop',b'A');evB=Event('stop',b'B');R=reward_compile([(x,evA,evB,1)],[])
# Master z≤1, -margin*t+z≤1, Σt=1.
d=Dual(1,(1,1),(1,0),F(-1),((1,1),),(1,))
old=(1,0);new=(-1,0)
assert d.base_upper()==0 and d.reduced(old)==0 and d.reduced(new)==2
assert evaluate_reward(R,lambda x,e:F(e.contains(b'B')),nu=-1)[0]==0
assert evaluate_reward(R,lambda x,e:F(e.contains(b'A')),nu=-1)[0]==2
assert d.upper([old],[(1,2)],trivial=1)==1
d2=Dual(1,(1,1),(0,1),0,((1,1),),(1,));assert d2.upper([old,new],[],trivial=1)==1
# Signed anchor reward and private fee coefficient match exact master dual.
R=reward_compile([(x,evA,evB,2)],[(x,b'A',F(1,4),3,5)])
for y in (b'A',b'B'):
 p=F(y==b'A');q=F(y==b'B');fee=F(7);D=5;eta=F(2);nu=F(3)
 # Row coefficients -margin, -anchor Σ w p/A, +private fee/D.
 col=(-(p-q),-3*p/F(1,4),fee/D)
 v=Dual(D,(D,-D*4,9),(2,5,eta),nu,((2,0,0),),(1,))
 assert evaluate_reward(R,lambda x,e,y=y:F(e.contains(y)),fee,eta,D,nu)[0]==v.reduced(col)
# Verify dual robust correction by exhaustive feasible small integer masters.
for i in range(128):
 D=r.randrange(1,6);K=3;A0=2
 C=[tuple(F(r.randrange(-3,5))for j in range(A0))for k in range(K)]
 Z=(tuple(F(r.randrange(0,4))for j in range(A0)),)
 lam=tuple(F(r.randrange(0,4))for j in range(A0));nu=F(r.randrange(-3,4));c=min(F(3),dot(lam,Z[0]));rhs=tuple(F(r.randrange(-2,10))for j in range(A0));d=Dual(D,rhs,lam,nu,Z,(c,))
 R=max(d.reduced(x)for x in C);B=d.upper(C[:1],[(D,max(d.reduced(x)for x in C[1:]))])
 for t in itertools.product(range(D+1),repeat=K):
  if sum(t)!=D:continue
  for z in (0,1):
   if all(sum(t[k]*C[k][i]for k in range(K))+z*Z[0][i]<=rhs[i]for i in range(A0)):
    assert c*z<=B;dual+=1
print(json.dumps(dict(trie_extrema_controls=trie,context_merge_controls=groups,finite_menu_controls=finite,robust_dual_feasible_controls=dual,explicit_price_and_anchor_controls=6)))


# Additional separately executed nontrivial varying-context and resource controls.
r=random.Random(912);A=(65,66);W=[bytes(v)for n in range(4)for v in itertools.product(A,repeat=n)];n=0
for _ in range(128):
 R={}
 for x in (b'x',b'y',b'z'):
  for i in range(12):
   e=Event('prefix'if r.randrange(2)else'stop',r.choice(W));R[x,e]=F(r.randrange(-5,6),r.randrange(1,5))
 G=[]
 for i in range(12):
  f={x:r.choice(W)for x in (b'x',b'y',b'z')}
  G.append(Candidate(i,F(r.randrange(20)),lambda x,e,f=f:F(e.contains(f[x]))))
 T=[evaluate_reward(R,c.mass,c.fee,2,8,F(1,3))[0]for c in G];p=finite_price(G,R,2,8,F(1,3),A);assert p['certified']and p['upper']==max(T);n+=1
R={(b'x',Event('prefix',b'A')):F(5)}
a=Candidate('winner',F(0),lambda x,e:F(e.contains(b'A')))
def bad(*_):raise AssertionError('dominated price wrongly evaluated')
b=Candidate('expensive',F(100),bad)
p=finite_price([a,b],R,1,1,0,A);assert p['certified']and p['lower']==5 and p['stats']['oracle_pruned']==1
p=finite_price([a],R,1,1,0,A,0);assert not p['certified']and p['lower']is None and p['upper']==5
p=finite_price([Candidate('interval',F(0),lambda x,e:(0,1))],R,1,1,0,A);assert not p['certified']and p['lower']==0 and p['upper']==5
assert omitted_reward_bound(3,(F(1,4),F(1,2)),-2,7)==(2,F(13,2))
print(json.dumps(dict(nontrivial_finite_menu_controls=n,oracle_prune_and_budget_controls=3,omitted_interval_controls=1)))
