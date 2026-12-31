from bayes_structure_equiv import *
from bayes_structure_mix import *
from itertools import product
from collections import Counter,defaultdict
import random,json

def words(A,n):
 for k in range(n+1):yield from product(range(A),repeat=k)
class AffDir:
 def __init__(self,v):
  self.v=v;self.A=v.A;self.start=v.state;self.rows=len(v.m.priors);self.init=tuple(x for r in range(self.rows)for x in v.beta(r))
 def step(self,s,y):return self.v.m.step(s,y)
 def update(self,s,y,z):
  x=list(z);x[self.v.m.head(s)*self.A+y]+=1;return tuple(x)
 def law(self,s,z):
  a=self.v.m.head(s)*self.A;r=z[a:a+self.A];return tuple(x/sum(r)for x in r)
def verify_witness(a,b,z):
 if z["status"]=="different":
  h,y=z["history"],z["byte"];assert a.conditional(h)[y]!=b.conditional(h)[y]
  if a.prob(h)==b.prob(h):assert a.prob(h+(y,))!=b.prob(h+(y,))
def exact_mix_prob(states,w,go,heads,start,word):
 return sum(p*View(Machine(go,heads,b,start)).prob(word)for b,p in zip(states,w))
def main():
 C=Counter();rng=random.Random(20261231)
 # Current law same, transient concentration never reused -> exact equality
 # beyond identical count/history or full row-bijection conditions.
 a=View(Machine([[1,1],[1,1]],[0,1],[[1,1],[2,3]]));b=View(Machine([[1,1],[1,1]],[0,1],[[2,2],[2,3]]))
 z=equivalent(a,b,fast=False);assert z["status"]=="equal" and z["mode"]=="lift6";C["transient_equal"]+=1
 # Branch-specific aliases never jointly visited: one row shared across
 # mutually exclusive future branches vs two distinct equal-prior rows.
 a2=View(Machine([[1,2],[1,1],[2,2]],[0,1,1],[[1,1],[2,3]]))
 b2=View(Machine([[1,2],[1,1],[2,2]],[0,1,2],[[1,1],[2,3],[2,3]]))
 z=equivalent(a2,b2,fast=False);assert z["status"]=="equal"and z["mode"]=="lift6";C["exclusive_alias_equal"]+=1
 # Recurrent equal ratios but different total concentrations: after one
 # observation, unequal; cannot merge only by q or current p.
 c=View(Machine([[0,0]],[0],[[1,1]]));d=View(Machine([[0,0]],[0],[[2,2]]))
 z=equivalent(c,d,fast=False);assert z["status"]=="different"and z["mode"]=="lift6";verify_witness(c,d,z);C["same_now_different"]+=1
 # Identical graph+current row, different OTHER row history.
 e=View(Machine([[1,1],[0,0]],[0,1],[[1,1],[2,3]]))
 f=View(e.m,counts={1:{0:9}})
 assert e.law()==f.law();z=equivalent(e,f);assert z["status"]=="different";verify_witness(e,f,z);C["other_count_history"]+=1
 for A,B in ((a,b),(a2,b2),(c,d),(e,f)):
  p=equivalent(A,B,fast=False);q=affine_equivalent(AffDir(A),AffDir(B))
  assert p["status"]==q["status"];C["cross_lift"]+=1
  if p["status"]=="equal":
   for w in words(2,6):assert A.prob(w)==B.prob(w);C["equal_word"]+=1
 # Arbitrary small deterministic graphs and history rows, compare specialized
 # 6d and independently generated general degree2 affine state closure.
 for k in range(100):
  def mk():
   A=2;n=rng.randrange(1,4);m=rng.randrange(1,n+1)
   go=[[rng.randrange(n)for _ in range(A)]for _ in range(n)];h=[rng.randrange(m)for _ in range(n)];B=[[rng.randrange(1,5)for _ in range(A)]for _ in range(m)]
   return View(Machine(go,h,B),state=rng.randrange(n),counts={q:{y:rng.randrange(3)for y in range(A)}for q in range(m)})
  x=mk()
  if k%3==0:
   # Exact same control law, renamed control states/heads. Actual counts
   # histories reindexed, not reinitialized.
   m=x.m;n=len(m.go);p=list(reversed(range(n)));r=list(reversed(range(len(m.priors))))
   go=[None]*n;h=[None]*n;B=[None]*len(r)
   for i,g in enumerate(m.go):go[p[i]]=[p[z]for z in g];h[p[i]]=r[m.heads[i]]
   for i,beta in enumerate(m.priors):B[r[i]]=beta
   y=View(Machine(go,h,B,start=p[m.start]),state=p[x.state],counts={r[i]:a for i,a in x.C.items()})
  else:y=mk()
  z=equivalent(x,y,fast=False);v=affine_equivalent(AffDir(x),AffDir(y));assert z["status"]==v["status"];C["cross_lift"]+=1
  if z["status"]=="different":verify_witness(x,y,z);assert len(z["history"])<=6*z["pairs"]-1;C["witness"]+=1
  else:
   for w in words(2,4):assert x.prob(w)==y.prob(w);C["equal_word"]+=1
 assert equivalent(a,b,max_units=0)["status"]=="unresolved";C["budget"]+=1
 # General affine update: equivalent representations z'=2z+3 with fading
 # and reset. Counter values rational and unbounded history, positive law.
 class Aff:
  A=2;start=0
  def __init__(self,rep):self.rep=rep;self.init=(F(5)if rep else F(1),)
  def step(self,s,y):return y
  def old(self,z):return (z[0]-3)/2 if self.rep else z[0]
  def update(self,s,y,z):
   x=self.old(z);v=x*F(2,3)+y+1 if s==0 else F(y+1)
   return (2*v+3 if self.rep else v,)
  def law(self,s,z):
   x=self.old(z);return ((x+1)/(x+2),1/(x+2))
 r=affine_equivalent(Aff(False),Aff(True));assert r["status"]=="equal";C["affine_reencode"]+=1
 # Actual prefix-free code prior and posterior mixture exact all words;
 # exact coalescence lowers resource and preserves future raw law.
 w,_=prefix_prior((b"A",b"BC",b"DEF"));assert w[0]/w[1]==256 and w[1]/w[2]==256
 p,escape=prefix_prior((b"A",b"BC",b"DEF"),escape=True);assert sum(p)+escape==1;C["prefix_prior"]+=1
 try:prefix_prior((b"a",b"ab"));raise AssertionError("not rejected")
 except ValueError:pass
 views=[a,b,c];post=Posterior(views,w)
 for word in words(2,5):
  assert post.prob(word)==sum(z*v.prob(word)for z,v in zip(w,views));C["mixture_word"]+=1
 old=Posterior(post.views,post.w)
 # Declared simple logical resource: each component one control byte and
 # count entries, and exact rational weight numerator/denominator bytes.
 def cost(vs,w):
  return sum(1+sum(2+max(1,(n.bit_length()+7)//8)for row in v.C.values()for n in row.values())+max(1,(x.numerator.bit_length()+7)//8)+max(1,(x.denominator.bit_length()+7)//8)for v,x in zip(vs,w))
 z=post.merge_equal(cost);assert z["remaining"]==2 and cost(post.views,post.w)<cost(old.views,old.w)
 for word in words(2,5):assert post.prob(word)==old.prob(word);C["coalesced_word"]+=1
 # Same row graph Dirichlet mixture identity over all latent unknown
 # hypothetical draws, including multiple heads and integer shifts of
 # rational prior. Partial sibling contraction remains exact.
 beta=((F(3,2),F(5,2),F(1)),(F(1),F(2),F(3)))
 S={beta:F(1)}
 for q in (0,1,0):
  P=defaultdict(F)
  for st,w in S.items():
   B=sum(st[q])
   for y,p in enumerate(st[q]):
    a=[list(r)for r in st];a[q][y]+=1;a=tuple(tuple(r)for r in a);P[a]+=w*p/B
  S=P
 st=tuple(S);w=tuple(S.values());assert density_identity(st,w,beta)["status"]=="equal";C["density_identity"]+=1
 z=contract_siblings(beta,st,w);assert z["states"]==(beta,)and z["weights"]==(1,);C["multilevel_contract"]+=1
 assert density_compare(st,w,z["states"],z["weights"])["status"]=="equal";C["density_compare"]+=1
 beta=((F(1),F(1)),);st=(((F(2),F(1)),),((F(1),F(2)),));w=(F(3,4),F(1,4))
 z=contract_siblings(beta,st,w);assert len(z["states"])==2 and density_compare(st,w,z["states"],z["weights"])["status"]=="equal";C["partial_contract"]+=1
 assert density_identity(st,w,beta)["status"]=="different_density";C["unequal_density"]+=1
 assert density_identity(st,w,beta,max_terms=0)["status"]=="unresolved";C["budget"]+=1
 # Random aligned row mixtures, exact integer-shift monomial domination
 # bounds all tested word cylinders (the theorem is all lengths).
 go=[[1,0],[0,1]];heads=[0,1]
 for k in range(70):
  beta=tuple(tuple(F(rng.randrange(1,5),2)for _ in range(2))for q in range(2))
  st=tuple(tuple(tuple(x+rng.randrange(3)for x in r)for r in beta)for _ in range(3))
  w=(F(1,5),F(2,5),F(2,5));z=density_dominance(beta,st,w);assert z["status"]=="bounded"
  for word in words(2,4):
   a=exact_mix_prob(st,w,go,heads,0,word);b=View(Machine(go,heads,beta)).prob(word);assert a<=z["constant"]*b;C["dominance_word"]+=1
  d=contract_siblings(beta,st,w)
  assert density_compare(st,w,d["states"],d["weights"])["status"]=="equal";C["density_compare"]+=1
 # Tiny posterior mass is not all-future pruning guarantee: Dirichlet
 # (1,1) vs (2,1), future all category1 ratio(n+2)/2 unbounded.
 for n in (1,10,64):
  a=View(Machine([[0,0]],[0],[[1,1]])).prob((1,)*n);b=View(Machine([[0,0]],[0],[[2,1]])).prob((1,)*n)
  assert a/b==F(n+2,2);C["pruning_counterexample"]+=1
 # One-shot exact posterior ticket replacement regret coefficient (not
 # per-step rounding), and tail strict greedy certificate.
 w=(F(3,5),F(2,5));k=(1,1);R=ticket_once_bound(w,k)
 for word in words(2,4):
  a=w[0]*c.prob(word)+w[1]*View(Machine([[0,0]],[0],[[2,2]])).prob(word)
  b=(c.prob(word)+View(Machine([[0,0]],[0],[[2,2]])).prob(word))/2
  assert a<=R*b;C["ticket_once"]+=1
 assert simultaneous_bound((F(2),F(3)))==3
 for _ in range(200):
  a=[F(rng.randrange(20),20)for i in range(4)];tail=F(rng.randrange(10),20)
  y=tail_greedy(a,tail)
  if y is not None:
   for j in range(4):
    z=a.copy();z[j]+=tail;assert max(range(4),key=z.__getitem__)==y;C["tail"]+=1
 groups=[[("a",F(1)),("b",F(3,2))],[("c",F(1)),("d",F(2))]]
 costs={"a":10,"b":5,"c":7,"d":1}
 z=options_frontier(groups,lambda s:(sum(costs[x]for x in s),int("b"in s and "d"in s)),F(2))
 assert z["complete"] and all(x[0]<=2 for x in z["frontier"]);C["resource_frontier"]+=1
 print(json.dumps(dict(C),sort_keys=True))
if __name__=="__main__":main()
