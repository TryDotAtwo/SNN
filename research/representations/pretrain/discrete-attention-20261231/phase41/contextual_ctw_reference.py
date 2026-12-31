"""Exact variable-context Bayesian tree head with arbitrary deterministic
controller. Source-only proof controls; no corpus, no speed claim."""
from fractions import Fraction as F
from collections import Counter,defaultdict
from itertools import product
import random,math,json
def leaf(c,alpha):
 n=sum(c);v=F(1);A=sum(alpha)
 for k in range(len(c)):
  for j in range(c[k]):v*=alpha[k]+j
 for j in range(n):v/=A+j
 return v
def route(raw,t,D):
 # BOS padding as an actual symbol distinct from the raw alphabet.
 return tuple(raw[t-j]if t>=j else -1 for j in range(1,D+1))
def counts(raw,graph,D):
 s=0;C=defaultdict(Counter)
 for t,y in enumerate(raw):
  ctx=route(raw,t,D)
  for j in range(D+1):C[s,ctx[:j]][y]+=1
  s=graph[s][y]
 return C
def tree(C,S,D,K,alpha,pi=F(1,2),cache=None,dirty=None):
 # Missing child evidence=1; all legal context symbols (-1,0..K-1)
 # represent a deterministic partition of every visit.
 if cache is None:cache={}
 def rec(s,ctx):
  key=(s,ctx)
  if dirty is not None and key not in dirty and key in cache:return cache[key]
  c=C.get(key,{});a=leaf([c.get(y,0)for y in range(K)],alpha)
  if len(ctx)==D:b=a
  else:
   z=F(1)
   # Need recurse on all potential children that are present in C, or
   # dirty in a changed context. Absent zero counts contribute1.
   for a0 in range(-1,K):
    x=(s,ctx+(a0,))
    if x in C or (dirty is not None and x in dirty):z*=rec(s,ctx+(a0,))
   b=pi*a+(1-pi)*z
  cache[key]=b;return b
 return math.prod(rec(s,())for s in range(S)),cache
def edit_delta(raw,g,D,K,alpha,e):
 a,y,v=e;G=[r[:]for r in g];G[a][y]=v
 S=len(g);C=counts(raw,g,D);old,cache=tree(C,S,D,K,alpha)
 # Exact first divergence/rejoin while computing changed labels.
 base=[0]
 for y0 in raw:base.append(g[base[-1]][y0])
 s=0;dirty=set();delta=0
 for t,y0 in enumerate(raw):
  old_s=base[t]
  if old_s!=s:
   delta+=1;ctx=route(raw,t,D)
   for j in range(D+1):
    k=ctx[:j];u=(old_s,k);w=(s,k);C[u][y0]-=1;C[w][y0]+=1;assert C[u][y0]>=0
    dirty.add(u);dirty.add(w)
  s=G[s][y0]
 got,cache=tree(C,S,D,K,alpha,cache=cache,dirty=dirty);exact=counts(raw,G,D)
 # Compare all actual count histograms including zeros omitted.
 assert {k:+v for k,v in C.items()if +v}=={k:+v for k,v in exact.items()if +v}
 ref,_=tree(exact,S,D,K,alpha);assert got==ref
 return old,got,delta,len(dirty)
def test():
 rng=random.Random(21);norm=edits=prefix=0
 for K in range(2,4):
  for D in range(3):
   for S in range(1,4):
    for _ in range(5):
     G=[[rng.randrange(S)for y in range(K)]for s in range(S)];a=[F(rng.randrange(1,5),rng.randrange(1,4))for y in range(K)]
     raw=tuple(rng.randrange(K)for i in range(8));prev=F(1);p=F(1)
     for t,y in enumerate(raw):
      base,_=tree(counts(raw[:t],G,D),S,D,K,a);assert base==prev
      w=[]
      for v in range(K):
       x,_=tree(counts(raw[:t]+(v,),G,D),S,D,K,a);w.append(x/base)
      assert sum(w)==1 and min(w)>0;norm+=1;p*=w[y];prev=base*w[y];prefix+=1
     full,_=tree(counts(raw,G,D),S,D,K,a);assert p==full
     for s in range(S):
      for y in range(K):
       for v in range(S):
        if v==G[s][y]:continue
        edit_delta(raw,G,D,K,a,(s,y,v));edits+=1
 print(json.dumps(dict(full_next_law_checks=norm,exact_prefix_products=prefix,all_use_edit_delta_checks=edits,scope='constructed arbitrary finite alphabets and controllers only')))
if __name__=='__main__':test()
