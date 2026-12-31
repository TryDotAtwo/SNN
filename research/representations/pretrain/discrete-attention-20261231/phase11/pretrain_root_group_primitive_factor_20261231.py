"""Generic exact factorization of observed pair products in a group.
Input group law and inverse, complete observed products P_ab. No commutativity.
Return compact parametric solution set (one root per weak component).
"""
from collections import deque
from itertools import product,permutations
from random import Random
def factor(n,edges,mul,inv,e):
 edges=tuple(edges)
 adj=[[] for _ in range(n)]
 for a,b,p in edges:
  adj[a].append((b,p,False));adj[b].append((a,p,True))
 comp=[-1]*n;expr=[None]*n;roots=[]
 for r in range(n):
  if comp[r]>=0:continue
  c=len(roots);roots.append(r);comp[r]=c;expr[r]=(e,1,e)
  Q=deque([r])
  while Q:
   u=Q.popleft();L,s,R=expr[u]
   for v,p,rev in adj[u]:
    if comp[v]>=0:continue
    # forward h_v = h_u^{-1}p; reverse h_v = p h_u^{-1}.
    expr[v]=(mul(p,inv(R)),-s,inv(L)) if rev else (inv(R),-s,mul(inv(L),p))
    comp[v]=c;Q.append(v)
 clauses=[[] for _ in roots]
 for a,b,p in edges:
  L,s,R=expr[a];l,t,r=expr[b]
  A=mul(R,l);B=mul(mul(inv(L),p),inv(r))
  clauses[comp[a]].append(('conjugacy' if s==-t else 'square',s,A,B))
 return comp,expr,clauses
def feasible(x,clauses,mul,inv):
 for typ,s,A,B in clauses:
  z=x if s==1 else inv(x)
  if typ=='conjugacy':
   if mul(mul(z,A),inv(z))!=B:return False
  else:
   w=mul(z,A)
   if mul(w,w)!=mul(B,A):return False
 return True
def expand(rootvals,comp,expr,mul,inv):
 return tuple(mul(mul(L,rootvals[c] if s==1 else inv(rootvals[c])),R) for c,(L,s,R) in zip(comp,expr))
def solve(elements,n,edges,mul,inv,e):
 elements=tuple(elements);edges=tuple(edges)
 comp,expr,clauses=factor(n,edges,mul,inv,e)
 # Exact fallback for explicitly supplied finite group. No |G|^n candidates:
 # root fibers independent until query; expensive finite/infinite groups use native solvers.
 domains=[tuple(x for x in elements if feasible(x,C,mul,inv)) for C in clauses]
 return comp,expr,domains
def word(h,ws,mul,e):
 out=e
 for i in ws:out=mul(out,h[i])
 return out
def test():
 rng=Random(287);checks=0;querychecks=0;examples=0
 for nstate in (2,3):
  allg=tuple(permutations(range(nstate)));e=tuple(range(nstate))
  def mul(a,b):return tuple(a[b[i]] for i in range(nstate))
  def inv(a):return tuple(a.index(i) for i in range(nstate))
  for n in range(1,5):
   for k in range(60):
    gt=tuple(rng.choice(allg) for _ in range(n));edges=[]
    for _ in range(rng.randrange(n*n+1)):
     a,b=rng.randrange(n),rng.randrange(n)
     p=mul(gt[a],gt[b]) if rng.randrange(4) else rng.choice(allg)
     edges.append((a,b,p))
    comp,ex,domains=solve(allg,n,edges,mul,inv,e)
    got={expand(xs,comp,ex,mul,inv) for xs in product(*domains)}
    ref={h for h in product(allg,repeat=n) if all(mul(h[a],h[b])==p for a,b,p in edges)}
    assert got==ref;checks+=1
    for _ in range(5):
     ws=tuple(rng.randrange(n) for _ in range(rng.randrange(8)))
     assert {word(h,ws,mul,e) for h in got}=={word(h,ws,mul,e) for h in ref};querychecks+=1
 # No assumption that primitive itself identified. Bipartite one edge A*B known,
 # all even powers AB exact independent of root, A ambiguous.
 S=tuple(permutations(range(3)));e=(0,1,2);p=(1,2,0)
 def mul(a,b):return tuple(a[b[i]] for i in range(3))
 def inv(a):return tuple(a.index(i) for i in range(3))
 c,f,D=solve(S,2,[(0,1,p)],mul,inv,e);H=[expand(x,c,f,mul,inv) for x in product(*D)]
 assert len(H)==6 and len({h[0] for h in H})==6 and {word(h,(0,1,0,1),mul,e) for h in H}=={mul(p,p)}
 print({'graph_solution_sets':checks,'query_supports':querychecks,'identification_counterexample':True})
if __name__=='__main__':test()
