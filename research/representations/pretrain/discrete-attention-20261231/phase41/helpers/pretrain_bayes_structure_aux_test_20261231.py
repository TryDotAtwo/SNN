from bayes_structure_equiv import *
from bayes_structure_mix import *
from bayes_structure_tail import *
from bayes_structure_share import ProductCounts,partitions
from itertools import product,combinations
from collections import Counter,defaultdict
import random,json

def main():
 C=Counter();rng=random.Random(20261231)
 M=[Machine([[0,0]],[0],[[1,1]]),Machine([[0,0]],[0],[[2,1]]),Machine([[0,0]],[0],[[1,3]])]
 # Fixed pre-data fair prefix grammar: 0,10,110 valid,111 fallback to A.
 def parser(p):
  if p in("", "1","11"):return ("branch",None)
  if p in("0","10","110"):
   i=("0","10","110").index(p);return ("leaf",i,View(M[i]))
  return ("invalid",None)
 def fallback():return 0,View(M[0])
 full=Posterior([View(m)for m in M],[F(5,8),F(1,4),F(1,8)])
 z=LazyPrior(2,3,parser,fallback);z.invariant()
 def check():
  p=full.law();b=z.bounds()
  assert all(x<=y<=w for x,y,w in zip(b["lower"],p,b["upper"]))
  assert all(x<=b["regret_ratio"]*y for x,y in zip(p,b["envelope"]))
  if b["greedy"]is not None:assert b["greedy"]==max(range(2),key=p.__getitem__)
  if not z.pending:assert b["lower"]==p==b["upper"]
  C["lazy_box"]+=1
 check();z.expand("");z.expand("0");check()
 for y in (1,0,1):z.observe(y);full.observe(y);check()
 z.expand("1");assert z.expand("10",max_units=0)["status"]=="deferred";C["defer"]+=1
 z.expand("10");check();z.expand("11");z.expand("110");check();z.expand("111");check()
 assert z.active[0][0]==F(5,8)and len(z.active)==3
 assert z.ledger["replayed_bytes"]==6;C["prior_mass"]+=1
 # Cover exact known upper tail by full cell resolution, compare brute sets.
 for _ in range(100):
  n=rng.randrange(1,8);c=[(i,F(rng.randrange(1,15),64),rng.randrange(1,8))for i in range(n)]
  t=rng.choice([F(0),F(1,8),F(1,4)]);need=max(F(0),sum(x[1]for x in c)-t)
  r=min_cover(c,t);vals=[]
  for k in range(n+1):
   for a in combinations(range(n),k):
    if sum(c[i][1]for i in a)>=need:vals.append(sum(c[i][2]for i in a))
  assert r["complete"]and r["cost"]==min(vals);C["cover"]+=1
  assert sum(c[i][1]for i in r["plan"])>=need
 # Exact robust uncertainty envelope minimax ratio and one-symbol special.
 for _ in range(100):
  a=tuple(F(rng.randrange(1,8),32)for _ in range(3));t=F(rng.randrange(10),32);b=conditional_box(a,t)
  for y in range(3):
   u=list(a);u[y]+=t;u=[x/sum(u)for x in u]
   assert u[y]==b["upper"][y] and u[y]/b["envelope"][y]==b["regret_ratio"]
   C["sharp_envelope"]+=1
 assert conditional_box((F(1,8),),F(1,2))["regret_ratio"]==1
 # Derived aligned group options, no free reference enumeration.
 beta=((F(1),F(1)),);st=(((F(2),F(1)),),((F(1),F(2)),))
 z=aligned_options(st,(F(1,2),F(1,2)),lambda s,w:(len(s),),max_ratio=1)
 assert len(z["options"])==1 and z["options"][0]["states"]==(beta,)and z["options"][0]["ratio"]==1;C["exact_option"]+=1
 z=aligned_options(st,(F(3,4),F(1,4)),lambda s,w:(len(s),),max_ratio=2)
 assert any(len(a["states"])==1 and a["ratio"]>=1 for a in z["options"]);C["robust_option"]+=1
 # Group count storage exact on arbitrary finite causal controllers. No
 # corpus; independent direct marginal count histories for all groups.
 for _ in range(80):
  A=3;S=[rng.randrange(1,5)for _ in range(3)];fs=[[[rng.randrange(n)for y in range(A)]for s in range(n)]for n in S]
  qs=rng.randrange(1,4);base=[[rng.randrange(qs)for y in range(A)]for _ in range(qs)]
  for p in partitions(3):
   d=ProductCounts(fs,p);ref=[defaultdict(Counter)for f in fs];s=[0]*3;q=0
   for t in range(20):
    for h in range(3):
     for j in range(S[h]):assert d.read(h,q,j)==ref[h][q,j];C["count_marginal"]+=1
    y=rng.randrange(A)
    for h in range(3):ref[h][q,s[h]][y]+=1
    d.observe(q,y);s=[f[x][y]for f,x in zip(fs,s)];q=base[q][y]
    assert d.s==s
 print(json.dumps(dict(C),sort_keys=True))
if __name__=="__main__":main()
