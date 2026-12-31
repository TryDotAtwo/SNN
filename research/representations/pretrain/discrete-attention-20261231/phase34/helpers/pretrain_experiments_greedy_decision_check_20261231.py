"""Independent exact free-rollout controls. No real source."""
import random,itertools,collections,json,time
from fractions import Fraction as F
from decision import *
from greedy_compile import *
r=random.Random(44231);A=(65,66,EOS);words=[bytes(x)for n in range(4)for x in itertools.product(A[:2],repeat=n)]
def grid(K,D):
 return [t for t in itertools.product(range(D+1),repeat=K)if sum(t)==D and t[0]>=1]
def laws(K):
 out=[]
 for j in range(K):
  v=[r.randrange(1 if not j else 0,8)for y in words]
  if not sum(v):v[0]=1
  out.append(FiniteLaw({y:F(x,sum(v))for y,x in zip(words,v)if x}))
 return out
checks=0;positions=0;cuts=0;search=0;maps=0;st=time.perf_counter()
for i in range(120):
 K=r.randrange(2,5);D=r.randrange(2,7);G=grid(K,D);L=laws(K);w=[1<<r.randrange(4)for j in range(K)];tie=(lambda z:-z)if i%2 else(lambda z:z)
 for y in r.sample(words,5):
  row,term,meta=compile_greedy(L,w,y,A,tie);positions+=meta['positions'];cuts+=meta['unique_cuts']
  for t in G:
   # Independent rollout computes joint prefix/stop sums by literal finite
   # distribution filtering, not trie compiler or target-specific branches.
   h=b''
   while True:
    p={z:sum(t0*w0*sum(v for s,v in f.s.items()if (s==h if z==EOS else s.startswith(h+bytes([z]))))for t0,w0,f in zip(t,w,L))for z in A}
    m=max(p.values());assert m>0;z=min((z for z,v in p.items()if v==m),key=tie)
    if z==EOS:break
    h+=bytes([z]);assert len(h)<=3
   assert row.correct(t)==(h==y)
   p=F(sum(t0*w0*f.stop(y)for t0,w0,f in zip(t,w,L)),sum(t0*w0 for t0,w0 in zip(t,w)))
   # Term reduced by a fixed global scale: relative ratios checked in Search below.
   if p>F(1,2):assert h==y and finite_map(L,w,t)==y;maps+=1
   checks+=1
 if i<36:
  rows=[];T=[];truth=[];t0=r.choice(G)
  for j in range(4):
   Q=laws(K);w=[1<<r.randrange(3)for k in range(K)];y=r.choice(words);a,b,_=compile_greedy(Q,w,y,A,tie)
   rows.append(a);T.append(b);truth.append((Q,w,y))
  lik=Likelihood(T,t0)
  def actual(t):
   v=0;p=F(1)
   for Q,w,y in truth:
    h,ok,_=rollout(Q,w,t,A,tie,5);v+=ok and h==y
    p*=F(sum(t0*w0*f.stop(y)for t0,w0,f in zip(t,w,Q)),sum(t0*w0 for t0,w0 in zip(t,w)))
   return v,p
  z,p0=actual(t0);opt=max(actual(t)[0]for t in G if actual(t)[1]>=p0)
  X=Search(rows,lik,D,[1]+[0]*(K-1),[D]*K).solve(t0);assert X['exact']and X['correct']==opt;search+=1
# MAP vs free greedy are distinct even on a finite proper law.
L=[FiniteLaw({b'A':F(2,5),b'BA':F(3,10),b'BB':F(3,10)})]
assert finite_map(L,[1],[1])==b'A'
assert rollout(L,[1],[1],A,lambda z:z,8)[:2]==(b'BA',True)
assert not compile_greedy(L,[1],b'A',A)[0].correct((1,))
assert compile_greedy(L,[1],b'BA',A)[0].correct((1,))
# Proper finite-stop distribution, but greedy continues forever: 2/3 A vs1/3 EOS.
class Geo:
 def prefix(self,h):return F(2,3)**len(h)if all(y==65 for y in h)else F(0)
 def stop(self,h):return self.prefix(h)/3
 def children(self,h):
  p=self.prefix(h);return {65:2*p/3,EOS:p/3}
g=[Geo()]
assert rollout(g,[1],[1],(65,EOS),max_steps=40)[:2]==(b'A'*40,False)
for i in range(5):assert not compile_greedy(g,[1],b'A'*i,(65,EOS))[0].correct((1,))
print(json.dumps(dict(random=120,exact_rollout_constraints=checks,target_prefix_positions=positions,unique_cuts=cuts,constrained_searches=search,over_half_controls=maps,map_greedy_distinction=2,proper_nonterminating_greedy_controls=6,wall=time.perf_counter()-st)))


# Independently executed explicit controls (random trials yielded no >1/2 word).
A=(65,66,EOS);L=[FiniteLaw({b'A':F(3,5),b'BA':F(1,5),b'BB':F(1,5)})]
assert finite_map(L,[1],[1])==b'A' and rollout(L,[1],[1],A,max_steps=8)[:2]==(b'A',True)
Q=[FiniteLaw({b'':F(1,2),b'A':F(1,2)})]
for tie,y in ((lambda z:z,b'A'),(lambda z:-z,b'')):
 assert rollout(Q,[1],[1],A,tie,4)[:2]==(y,True)
 assert compile_greedy(Q,[1],y,A,tie)[0].correct((1,))
print(json.dumps(dict(explicit_over_half_and_EOS_tie_controls=3)))
