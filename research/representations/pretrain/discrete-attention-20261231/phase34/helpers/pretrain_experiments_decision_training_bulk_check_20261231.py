"""Independent exact random complete support and tie controls for bulk compiler."""
import random,json,collections,math
from fractions import Fraction as F
from decision_bulk import coeff,bulk,exact_target,MAX
r=random.Random(39);N=144;cnt=0;stats=collections.Counter()
for _ in range(N):
 K=r.randrange(2,7);U=r.randrange(2,14);keys=[bytes([i])for i in range(U)];Y=r.choice(keys)
 def D(base=False):
  a=[r.randint(1 if base else 0,11)for i in range(U)]
  if not sum(a):a[0]=1
  return {k:F(x,sum(a))for k,x in zip(keys,a)if x}
 B=D(True);G=[D()for j in range(K-1)]
 tickets=[]
 for j in range(r.randrange(2,20)):
  t=[0]*K
  for _ in range(14):t[r.randrange(K)]+=1
  tickets.append(t)
 w=[1<<r.randrange(6)for j in range(K)];noise=r.randrange(1,256);Q,S=coeff(tickets,w,noise)
 # Exercise actual max-safe S, coarse forced intervals, and big-int fallback.
 for p in (S,min(S,2),0):
  v=bulk(B,G,Y,keys,Q,p,stats)
  exact=[exact_target(B,G,Y,c,keys)for c in Q]
  assert list(v)==exact
  cnt+=len(Q)
print(json.dumps(dict(trials=N,decisions=cnt,stats=dict(stats))))

