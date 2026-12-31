"""Independent exhaustive finite controls, no actual corpus."""
import random,math,itertools,json,time
from fractions import Fraction as F
from decision import *
rng=random.Random(32761)
def grid(K,D,l,u):
 def f(j,a,p):
  if j==K:
   if a==0:yield tuple(p)
   return
  for v in range(l[j],min(u[j],a)+1):yield from f(j+1,a-v,p+[v])
 return list(f(0,D,[]))
def dist(A,base=False):
 z=[rng.randint(1 if base else 0,6)for i in range(A)]
 if not sum(z):z[rng.randrange(A)]=1
 return [F(n,sum(z))for n in z]
N=96;checks=0;boundchecks=0;cutoffchecks=0;oraclechecks=0;fracchecks=0
st=time.perf_counter()
for _ in range(N):
 K=rng.randrange(2,5);D=rng.randrange(3,9);l=[1]+[0]*(K-1);u=[D]*K;G=grid(K,D,l,u);t0=rng.choice(G);R=[];T=[];raw=[];A=rng.randrange(3,6)
 for i in range(rng.randrange(2,9)):
  w=[1<<rng.randrange(4)for _ in range(K)];P=[dist(A,True)]+[dist(A)for j in range(1,K)];y=rng.randrange(A)
  p=lambda z:tuple(w[j]*P[j][z]for j in range(K))
  c=[Cut.from_margin([a-b for a,b in zip(p(y),p(z))],z<y)for z in range(A)if z!=y]
  R.append(Row(tuple(c)));T.append(Term(integerize(p(y)),tuple(w)));raw.append((w,P,y))
 lik=Likelihood(T,t0);cost=[rng.randrange(1,6)for j in range(K)];resource=lambda t:7+sum(c for c,x in zip(cost,t)if x);cap=resource(t0)
 actual={}
 for t in G:
  p=F(1);v=0
  for w,P,y in raw:
   a=[sum(t[j]*w[j]*P[j][s]for j in range(K))for s in range(A)];z=sum(t[j]*w[j]for j in range(K));p*=a[y]/z;v+=int(max(range(A),key=lambda s:(a[s],-s))==y)
  actual[t]=(p,v)
  assert eval_count(R,t)==(v,0)
  checks+=1
 p0=actual[t0][0]
 for t,(p,v)in actual.items():assert lik.sign(t)==((p>p0)-(p<p0))
 valid=[t for t in G if resource(t)<=cap and actual[t][0]>=p0]
 opt=max(actual[t][1]for t in valid)
 S=Search(R,lik,D,l,u,resource,lambda a,b:activation_lb(a,b,D,7,cost),cap)
 x=S.solve(t0);assert x['exact']and x['correct']==opt;checks+=1
 pair=[t for t in valid if sum(a!=b for a,b in zip(t,t0))<=2];want=max(actual[t][1]for t in pair)
 x=S.transfer(t0);assert x['exact']and x['correct']==want;checks+=1
 x=S.solve(t0,node_limit=rng.randrange(1,5));assert x['correct']<=opt<=x['upper'];cutoffchecks+=1
 # Random box contains at least a known point.
 a=rng.choice(G);b=rng.choice(G);L=[min(x,y)for x,y in zip(a,b)];U=[max(x,y)for x,y in zip(a,b)]
 box=tighten(L,U,D);assert box is not None;L,U=box;V=grid(K,D,L,U)
 for z in lik.T:
  for s in (True,False):
   v,_,_=frac_extreme(z.a,z.b,L,U,D,s);assert v==(max if s else min)(z.ratio(t)for t in V);fracchecks+=1
 M=lik.coupled_amgm_upper(L,U,D)
 for t in V:
  z=sum(w*(x.ratio(t)/x.ratio(t0)-1)for x,w in ((x,x.weight)for x in lik.T))
  assert z<=M;boundchecks+=1
 assert activation_lb(L,U,D,7,cost)==min(resource(t)for t in V)
 # Exact separator starts with no cuts, produces first violated competitor.
 if _<24:
  def sep(c):
   def f(t):
    for a in c:
     if not a.satisfied(t):return False,a
    return True,None
   return f
  RR=[Row((),separator=sep(r.cuts))for r in R]
  SS=Search(RR,lik,D,l,u,resource,lambda a,b:activation_lb(a,b,D,7,cost),cap)
  x=SS.solve(t0);assert x['exact']and x['correct']==opt;oraclechecks+=1
# Proper geometric base: stop probability1/3, bytes A/B each1/3. Every stopped
# word probability 3^{-(n+1)}, tie lex. Exclude empty and both length1.
alpha=[65,66]
p=lambda s:F(1,3**len(s))
q=lambda s:F(1,3**(len(s)+1))
assert prefix_mode(alpha,p,q)[:3]==(b'',F(1,3),True)
assert prefix_mode(alpha,p,q,[b'',b'A',b'B'])[:3]==(b'AA',F(1,27),True)
print(json.dumps(dict(random_trials=N,score_controls=checks,box_bound_controls=boundchecks,fractional_extrema_controls=fracchecks,cutoff_controls=cutoffchecks,separation_oracle_controls=oraclechecks,mode_controls=2,wall=time.perf_counter()-st)))

