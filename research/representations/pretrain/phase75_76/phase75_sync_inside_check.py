from phase75_sync_inside import *
from functools import lru_cache
from itertools import product
import json
from time import perf_counter

def full(rules,W,x):
 @lru_cache(None)
 def f(w):
  A=Counter()
  for i,r in enumerate(rules):
   def visit(k,p,V,weight):
    if k==len(r.X):
     if p==len(w):A[b''.join(v if isinstance(v,bytes)else V[v]for v in r.Y)]+=weight
     return
    z=r.X[k]
    if isinstance(z,bytes):
     if w.startswith(z,p):visit(k+1,p+len(z),V,weight)
    else:
     for q in range(p+1,len(w)+1):
      if q-p>=len(w):continue
      for v,c in f(w[p:q]).items():visit(k+1,q,V+(v,),weight*c)
   visit(0,0,(),W[i])
  return A
 return f(x)
def main():
 t=perf_counter();R=(Rule((b'a',),(b'0',)),Rule((b'b',),(b'1',)),Rule((b'a',),(b'11',)),Rule((0,b'a'),(0,0)),Rule((b'b',0),(b'x',0)),Rule((0,1),(1,0)),Rule((b'a',0,b'b'),(0,b'z')),Rule((0,b'b',1),(0,1,0)),Rule((0,b'a',1),(b'k',)));W=tuple(range(1,len(R)+1));P=Inside(R,W,1<<27,30);N=0
 for n in range(1,5):
  for x in map(bytes,product(b'ab',repeat=n)):
   A=full(R,W,x);assert P.node(x).total==sum(A.values());Q={b'',b'?',*(w[:i]for w in A for i in range(len(w)+1))}
   for y in Q:
    assert P.count(x,y)==A[y] and P.prefix(x,y)==sum(c for w,c in A.items()if w.startswith(y)),(x,y,P.count(x,y),A[y]);N+=2
 q=WeightedModel(Model(b'',b'\n',tuple(sorted(r.wire()for r in R)),(1,1)),tuple(range(1,len(R)+1)));assert q.wire()==WeightedModel.read(q.wire()).wire();print(json.dumps(dict(status='PASS',exact_queries=N,seconds=perf_counter()-t,stats=P.stats())))
if __name__=='__main__':main()
