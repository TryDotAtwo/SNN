"""Exact source-free control of consensus vs full derivation enumeration."""
from phase75_sync_grammar import *
from itertools import product
from functools import lru_cache
from phase75_sync_grammar_fit import factor_output,inverse_unary
from time import perf_counter
import json

def brute(rules,x):
 @lru_cache(None)
 def f(w):
  A=set()
  for r in rules:
   def visit(k,p,V):
    if k==len(r.X):
     if p==len(w):A.add(b''.join(v if isinstance(v,bytes)else V[v]for v in r.Y))
     return
    z=r.X[k]
    if isinstance(z,bytes):
     if w.startswith(z,p):visit(k+1,p+len(z),V)
    else:
     for j in range(p+1,len(w)+1):
      if j-p>=len(w):continue
      for v in f(w[p:j]):visit(k+1,j,V+(v,))
   visit(0,0,())
  return A
 return f(x)

def main():
 t=perf_counter();L=[Rule((b'a',),(b'0',)),Rule((b'b',),(b'1',)),Rule((0,b'a'),(0,0)),Rule((b'b',0),(b'x',0)),Rule((0,1),(1,0)),Rule((b'a',0,b'b'),(0,b'z')),Rule((0,b'b',1),(0,1,0)),Rule((b'a',),(b'2',)),Rule((0,b'a',1),(b'k',)),Rule((b'\xff',),(b'\xff',))];families=[L[:2],L[:4],L[:6],L[:7],L[:8],L[:9],L];n=0
 for R in families:
  M=Parser(tuple(R),1<<25,30)
  for m in range(1,6):
   for x in map(bytes,product(b'ab',repeat=m)):
    A=brute(tuple(R),x);B=M.parse(x);assert (not A and not B)or(len(A)==1 and set(B)==A)or(len(A)>1 and len(B)==2 and set(B)<=A),(x,A,B,R);n+=1
  for r in R:assert Rule.read(r.wire())==r
 z=b'\xffA\x00';assert unpat(pat((z,0,b'\xff')))==(z,0,b'\xff')
 I=Rule((b'u',0,b'v'),(0,b'x',0));assert inverse_unary(b'uABv',b'ABxAB',I)==(b'AB',b'AB');assert inverse_unary(b'uABv',b'ABxCD',I)is None
 W=Rule((0,b'z',1),(1,0,1));V=(b'ABC',b'def');y=W.apply(V,1<<20);P=factor_output(y,V);assert b''.join(x if isinstance(x,bytes)else V[x]for x in P)==y
 print(json.dumps(dict(status='PASS',consensus_cases=n,seconds=perf_counter()-t)))
if __name__=='__main__':main()
