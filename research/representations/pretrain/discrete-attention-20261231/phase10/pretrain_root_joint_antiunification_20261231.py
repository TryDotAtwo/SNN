"""Synchronous n-ary first-order anti-unifier and deterministic rewrite criterion."""
from random import Random
def term(symbol,*kids):return ('T',symbol,tuple(kids))
def var(i):return ('V',i)
def vars(t):
 if t[0]=='V':return {t[1]}
 return set().union(*(vars(x) for x in t[2])) if t[2] else set()
def inst(t,sub):
 return sub[t[1]] if t[0]=='V' else term(t[1],*(inst(x,sub) for x in t[2]))
def lgg(ts):
 memo={};tuples=[]
 def go(xs):
  if all(x==xs[0] for x in xs):return xs[0]
  if all(x[0]=='T' and x[1]==xs[0][1] and len(x[2])==len(xs[0][2]) for x in xs):
   return term(xs[0][1],*(go(tuple(x[2][j] for x in xs)) for j in range(len(xs[0][2]))))
  if xs not in memo:memo[xs]=len(tuples);tuples.append(xs)
  return var(memo[xs])
 g=go(tuple(ts))
 return g,[{j:t[i] for j,t in enumerate(tuples)} for i in range(len(ts))]
def infer(pairs):
 g,subs=lgg([term('PAIR',a,b) for a,b in pairs]);a,b=g[2]
 assert all(inst(g,s)==term('PAIR',x,y) for (x,y),s in zip(pairs,subs))
 return a,b,vars(b)<=vars(a)
def match(p,x,S):
 if p[0]=='V':
  return S.setdefault(p[1],x)==x
 if x[0]!='T' or p[1]!=x[1] or len(p[2])!=len(x[2]):return False
 return all(match(a,b,S) for a,b in zip(p[2],x[2]))
def test():
 rng=Random(775);checks=0
 def rand(d,allow):
  if not d or rng.randrange(3)==0:
   if allow and rng.randrange(2):return var(rng.randrange(3))
   return term(rng.randrange(4))
  return term(rng.randrange(4),*(rand(d-1,allow) for _ in range(rng.randrange(1,4))))
 for i in range(1500):
  P=rand(3,True);Q=rand(3,True)
  if not vars(Q)<=vars(P):P=term('inputs',P,*(var(i) for i in sorted(vars(Q)-vars(P))))
  pairs=[]
  for j in range(rng.randrange(2,7)):
   s={i:rand(2,False) for i in vars(P)};pairs.append((inst(P,s),inst(Q,s)))
  a,b,ok=infer(pairs);assert ok
  for x,y in pairs:
   S={};assert match(a,x,S) and inst(b,S)==y;checks+=1
 # Actual conflicting literal output for identical input has no deterministic simple rewrite.
 assert not infer([(term('x'),term('u')),(term('x'),term('v'))])[2]
 print({'synchronous_lgg_example_checks':checks})
if __name__=="__main__":test()
