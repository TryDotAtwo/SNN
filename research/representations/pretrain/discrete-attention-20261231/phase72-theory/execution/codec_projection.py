"""Eliminate private physical encoding choices BEFORE semantic version count.
Reuse behavioral quotient sparse factor join/eliminate; exact declared
nonnegative factorized code costs, no raw or actual codec assumptions.
"""
from dataclasses import dataclass
from math import prod
from time import perf_counter
from behavior_quotient import Factor,CostFactor,Ledger,Refused,product_factors,reduce_var

class MinPlus:
 one=0
 def mul(self,a,b):return a+b
 def add(self,a,b):return min(a,b)
 def cells(self,x):return 1
 def better(self,a,b):return a<b

@dataclass
class Projection:
 semantic:int
 dims:tuple
 factors:tuple # CostFactor on semantic original variables only
 order:tuple
 back:dict
 def fee(self,a):
  if len(a)!=self.semantic or any(not 0<=v<self.dims[i]for i,v in enumerate(a)):raise ValueError('semantic assignment')
  z=0
  for f in self.factors:
   k=tuple(a[i]for i in f.scope)
   if k not in f.fees:return None
   z+=f.fees[k]
  return z
 def codec(self,a):
  if self.fee(a)is None:return None
  x=dict(enumerate(a))
  for i in reversed(self.order):
   s,b=self.back[i];x[i]=b[tuple(x[j]for j in s)]
  return tuple(x[i]for i in range(self.semantic,len(self.dims)))

def project_codec(semantic_dims,private_dims,fees,*,ledger=None):
 """Min-plus existential private representation elimination. Every fee
 factor exact actual byte contribution (including constraints; missing
 row invalid). If only lower decomposition, projected min still lower,
 semantic counts would be optimistic, not exact actual budget."""
 semantic_dims=tuple(semantic_dims);private_dims=tuple(private_dims);D=semantic_dims+private_dims;P=len(semantic_dims)
 if any(type(n)!=int or n<1 for n in D):raise ValueError('finite code dimensions')
 L=ledger or Ledger();A=[];S=MinPlus();V=set(range(P,len(D)));O=[];back={};width=0;t=perf_counter()
 try:
  for f in fees:
   if len(set(f.scope))!=len(f.scope)or any(not 0<=j<len(D)for j in f.scope):raise ValueError('code scope')
   T={}
   for a,v in f.fees.items():
    if len(a)!=len(f.scope)or any(not 0<=x<D[j]for x,j in zip(a,f.scope))or type(v)!=int or v<0:raise ValueError('actual factorized fee')
    L.tick('code_factor_rows');T[a]=v;L.check(T)
   if not T:return None,dict(status='no valid codec')
   A.append(Factor(f.scope,T))
  for i in V:
   # Free code choice still existentially present, no multiplicity count.
   T={(j,):0 for j in range(D[i])};L.check(T);A.append(Factor((i,),T))
  while V:
   def key(v):
    J=set()
    for f in A:
     L.tick('private_order_scope_checks')
     if v in f.scope:J.update(f.scope)
    return(prod(D[j]for j in J),len(J),v)
   i=min(V,key=key);V.remove(i);O.append(i)
   q=len(set().union(*(set(f.scope)for f in A if i in f.scope)));width=max(width,q)
   B=[f for f in A if i in f.scope];A=[f for f in A if i not in f.scope]
   X=product_factors(B,S,L);Y,b=reduce_var(X,i,S,L,True)
   if not Y.T:return None,dict(status='no valid codec',ledger=L.report())
   A.append(Y);back[i]=b;L.tick('codec_backpointer_rows',len(b[1]))
  assert all(all(j<P for j in f.scope)for f in A)
  M=Projection(P,D,tuple(CostFactor(f.scope,f.T)for f in A),tuple(O),back)
  return M,dict(status='complete minimum code projection',private_vars=len(O),width=width,retained_fee_rows=sum(len(f.fees)for f in M.factors),seconds=perf_counter()-t,ledger=L.report())
 except Refused as e:return None,dict(status='unresolved code projection',reason=str(e),seconds=perf_counter()-t,ledger=L.report())
