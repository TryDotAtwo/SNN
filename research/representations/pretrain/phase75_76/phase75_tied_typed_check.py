"""Independent exact constructed same-law check of tied edits/edge guards."""
from phase75_tied_edit import *
from phase75_root_type_guard import Typed,GuardedModel,Support
from itertools import product
from functools import lru_cache
import json

def brute(R,W,D,x):
 @lru_cache(None)
 def solve(y):
  S=defaultdict(Counter)
  for j,r in enumerate(R):
   if not W[j]:continue
   def walk(k,p,A,w):
    if k==len(r.X):
     if p==len(y):S[j][b''.join(v if isinstance(v,bytes)else A[v]for v in r.Y)]+=w
     return
    z=r.X[k]
    if isinstance(z,bytes):
     if y.startswith(z,p):walk(k+1,p+len(z),A,w)
    else:
     for t in range(p+1,len(y)+1):
      if t-p>=len(y):continue
      for child,V in solve(y[p:t]).items():
       if child in D.get((j,z),()):continue
       for q,v in V.items():walk(k+1,t,A+(q,),w*v)
   walk(0,0,(),W[j])
  return S
 return solve(x)
def main():
 t=perf_counter();R=(Rule((b'a',),(b'0',)),Rule((b'b',),(b'1',)),Rule((b'a',),(b'1',)),Rule((0,b'a'),(0,0)),Rule((0,b'b',1),(1,0,1)),Rule((0,1),(0,1)),Rule((b'b',0),(b'k',)));M=Inside(R,(1,)*len(R),1<<26,60);E=EditForest(M);D={(3,0):(2,),(4,0):(1,),(4,1):(0,),(5,0):(6,)};T=Typed(M,D);N=0;C=0
 for n in range(1,4):
  for x in map(bytes,product(b'ab',repeat=n)):
   A=brute(R,(1,)*len(R),D,x);assert T.query(x)=={j:sum(V.values())for j,V in A.items()};allv=brute(R,(1,)*len(R),{},x);Y={b'',b'?',*(w[:i]for V in allv.values()for w in V for i in range(len(w)+1))}
   for y in Y:
    for pre in (False,True):
     v={j:sum(n for w,n in V.items()if w.startswith(y)if pre)if pre else V[y]for j,V in A.items()};v={j:n for j,n in v.items()if n};assert T.query(x,y,pre)==v;C+=1
     q=E.count(x,y,pre)
     for j in range(len(R)):
      for k,w in enumerate((0,2)):
       W=[1]*len(R);W[j]=w;V=brute(R,W,{},x);d=sum(n for D0 in V.values()for y0,n in D0.items()if (y0.startswith(y)if pre else y0==y));assert getv(q,j,k)==d;N+=1
 print(json.dumps(dict(status='PASS',all_use_cases=N,typed_cases=C,seconds=perf_counter()-t)))
if __name__=='__main__':main()
