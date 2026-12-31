"""Exact finite controls of rational branch-and-cut; no real corpus."""
import random,json,math,itertools
from fractions import Fraction as F
from decision import *
from branch_cut import *
r=random.Random(12925)
def grid(K,D,l,u):
 return [v for v in itertools.product(*(range(a,b+1)for a,b in zip(l,u)))if sum(v)==D]
N=128;level=separated=affine=localized=pointreject=feasible_checks=bigm=nogood=0
for i in range(N):
 K=r.randrange(2,5);D=r.randrange(2,7);L=[1]+[0]*(K-1);U=[D]*K;G=grid(K,D,L,U);ref=r.choice(G)
 T=[];R=[]
 for j in range(r.randrange(2,7)):
  a=tuple(r.randrange(1,8)for k in range(K));b=tuple([D]*K)if i%2 else tuple(r.randrange(1,8)for k in range(K));T.append(Term(a,b,r.randrange(1,4)))
  c=Cut(tuple(r.randrange(-6,7)for k in range(K)),r.randrange(2));R.append(Row((c,),r.randrange(1,3)))
 lik=Likelihood(T,ref);feas=[t for t in G if lik.sign(t)>=0];want=max(eval_count(R,t)[0]for t in feas)
 # Rational lazy master enumeration as independent finite consumer; only
 # level cuts and exact no-good exclusions, no optimistic claim.
 A=G[:]
 while True:
  t=max(A,key=lambda x:eval_count(R,x)[0]);v=eval_count(R,t)[0]
  if lik.sign(t)>=0:assert v==want;break
  cut,meta=likelihood_cut(lik,t,L,U,D);level+=1
  for z in feas:assert cut.holds(z);feasible_checks+=1
  if i%2:assert meta['separates'];affine+=1
  if meta['separates']:A=[z for z in A if cut.holds(z)];separated+=1
  else:
   # On singleton, local chord is exact and strict cut separates.
   c,m=likelihood_cut(lik,t,t,t,D);assert not c.holds(t)and m['separates'];localized+=1
   # Exact disjoint no-good partition of original B, never loses other t.
   B=no_good_boxes(L,U,D,t);Z=[z for l,u in B for z in grid(K,D,l,u)]
   assert len(Z)==len(set(Z))and set(Z)==set(G)-{t};nogood+=1
   A.remove(t);pointreject+=1
 for j,row in enumerate(R):
  c=row.cuts[0];x,M=margin_gate(c,L,U,D,K,len(R),j)
  for t in G:
   z=[0]*len(R);assert x.holds(t+tuple(z));z[j]=1
   assert x.holds(t+tuple(z))==c.satisfied(t);bigm+=2
 # Master correctness and exact resource activation for all true feasible t.
 f=[r.randrange(4)for k in range(K)];cap=4+sum(v for v,t in zip(f,ref)if t);rows,obj=master(R,L,U,D,fees=f,fixed=4,cap=cap)
 for t in G:
  z=tuple(int(x.correct(t))for x in R);u=tuple(int(x>0)for x in t);x=t+z+u
  assert all(a.holds(x)for a in rows)==(4+sum(v for v,w in zip(f,t)if w)<=cap)
# Exact Farkas conflict and objective dual. Impossible t0>=1,t1>=1,sum<=1.
R=[Le((-1,0),-1),Le((0,-1),-1),Le((1,1),1)]
assert verify_infeasible(R,[1,1,1]);assert not verify_infeasible(R,[1,0,1]);assert verify_dual([Le((1,1,0),3),Le((0,0,1),1)],[1,2],(1,1,2))==5
# zero anchor strict positive row cut.
l=Likelihood([Term((1,0),(1,1))],(1,0));c,m=likelihood_cut(l,(0,1),(0,0),(1,1),1);assert not c.holds((0,1))and c.holds((1,0))and m['zero']
print(json.dumps(dict(random=N,level_cuts=level,separating=separated,affine_separating=affine,normalized_localized=localized,pointreject=pointreject,feasible_cut_checks=feasible_checks,bigm_checks=bigm,no_good_partition=nogood,dual_checks=3,zero_cut=1)))

