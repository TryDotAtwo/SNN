"""Constructed oracle capacity/screening controls only."""
import random,itertools,json,math
from fractions import Fraction as F
from greedy_compile import FiniteLaw,rollout,finite_map,EOS
from decision_capacity import *
r=random.Random(18);A=(65,66,EOS);W=[bytes(x)for n in range(3)for x in itertools.product(A[:2],repeat=n)]
def law():
 v=[r.randrange(1,7)for s in W];return {s:F(x,sum(v))for s,x in zip(W,v)}
maps=greed=replacements=screen=0
for i in range(128):
 P=law();y=r.choice(W);T=(lambda z:z)if i%2 else(lambda z:-z);H=FiniteLaw(P);tm=threshold(map_margins(P,y));tg=threshold(greedy_margins(H,y,A,T))
 for a in [F(j,8)for j in range(9)]:
  Y={s:(1-a)*v+a*int(s==y)for s,v in P.items()}
  assert (finite_map([FiniteLaw(Y)],[1],[1])==y)==tm.permits(a);maps+=1
  assert (rollout([FiniteLaw(Y)],[1],[1],A,T,8)[0]==y)==tg.permits(a);greed+=1
  # Any arbitrary Q that succeeds must satisfy pointwise oracle bound.
  for _ in range(3):
   Q=law();Z={s:(1-a)*P[s]+a*Q[s]for s in W};L=FiniteLaw(Z)
   if finite_map([L],[1],[1])==y:assert tm.permits(a)
   if rollout([L],[1],[1],A,T,8)[0]==y:assert tg.permits(a)
   maps+=1;greed+=1
  fm=[((1-a)*v,w)for v,w in map_margins(P,y)];fg=[((1-a)*v,w)for v,w in greedy_margins(H,y,A,T)]
  assert replacement_possible(fm,a)==tm.permits(a) and replacement_possible(fg,a)==tg.permits(a);replacements+=2
 p=[F(r.randrange(1,12),12)for j in range(5)];q=[F(r.randrange(13),12)for j in range(5)];w=[r.randrange(1,4)for j in range(5)]
 A0=sorted(set([F(0),F(1)]+[F(r.randrange(1,15),16)for j in range(5)]));R=birth_screen(p,q,w,A0)
 E=[a for a in A0 if math.prod((1-a+a*b/c)**v for c,b,v in zip(p,q,w))>=1]
 assert R['feasible']==E;screen+=len(A0)
# Equality derivative but differing target vector: strict concavity excludes.
assert birth_screen([F(1,2)]*2,[F(1,4),F(3,4)],[1,1],[0,F(1,256),1])['feasible']==[0]
assert birth_screen([F(1,2)]*2,[F(1,2)]*2,[1,1],[0,F(1,256),1])['feasible']==[0,F(1,256),1]
print(json.dumps(dict(random=128,map_capacity_controls=maps,greedy_capacity_controls=greed,replacement_controls=replacements,likelihood_grid_controls=screen,special_derivative_controls=2)))

