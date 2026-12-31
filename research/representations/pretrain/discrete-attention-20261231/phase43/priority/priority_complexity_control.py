"""Exact reduction from positive one-in-three satisfiability.
Source-only finite controls; no benchmark data.
"""
from learned_priority import Ordered,ExactPriority
from synchronous_macro import Rule
from itertools import product,combinations
def instance(n,clauses):
 leaf,marker,sep,end,out=range(n,n+5)
 L={(leaf,):()};R=[]
 for i in range(n):
  p=((0,i),(1,0));R.extend([Rule(p,()),Rule(p,((0,out),))])
 p=((0,marker),(1,0),(0,sep),(1,1),(0,sep),(1,2),(0,end))
 R.append(Rule(p,((1,0),(1,1),(1,2))))
 T={(marker,i,leaf,sep,j,leaf,sep,k,leaf,end):(out,)for i,j,k in clauses}
 return Ordered(L,R),T
def witness_order(assignment):
 return tuple(r for i,b in enumerate(assignment)for r in (2*i+b,2*i+1-b))+(2*len(assignment),)
def selftest():
 n=4;C=list(combinations(range(n),3));cases=0;assignments=0
 for bits in product((0,1),repeat=len(C)):
  clauses=[cl for cl,z in zip(C,bits)if z];M,T=instance(n,clauses)
  satisfiable=False
  for v in product((0,1),repeat=n):
   truth=all(sum(v[i]for i in cl)==1 for cl in clauses)
   order=witness_order(v);assert all(M.decode(x,order)==y for x,y in T.items())==truth
   satisfiable|=truth;assignments+=1
  q=ExactPriority(M).solve(T)
  assert (q['status']=='optimal')==satisfiable;cases+=1
 # Repeated variable clauses allowed in source, same shared priority yields same truth.
 M,T=instance(2,[(0,0,1),(1,1,0)]);assert ExactPriority(M).solve(T)['status']=='infeasible'
 return dict(positive_clause_systems=cases,assignment_checks=assignments,repeated_variable_unsat=True)
if __name__=='__main__':print(selftest())
