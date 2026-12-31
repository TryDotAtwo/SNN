"""Typed pure relational memory and exact all-use observer quotient.
Public deterministic last-writes; receiver supplies immutable causal
snapshot/lookup law. No source parser, search policy or data.
"""
from dataclasses import dataclass,field
from collections import defaultdict
from bisect import bisect_left

class Refused(RuntimeError):pass
def arity(n):
 if type(n)!=int or n<0:raise ValueError('nonnegative arity')
 return n
def fields(seq,n):
 A=tuple(seq)
 if any(type(i)!=int or not 0<=i<n for i in A):raise ValueError('field positions')
 return A
def project(A,I):return tuple(A[i]for i in I)

class Relation:
 """Exact mutable relation with unique key and ordered tuple value.
 Write is a committed public update, None value deletes. All
 projected indexes store actual primary keys. The default query
 chooses smallest existing candidate posting set or exact scan;
 no speculative index is forced on a one-use query.
 """
 def __init__(self,key_arity,value_arity,rows=()):
  self.k=arity(key_arity);self.v=arity(value_arity);self.n=self.k+self.v
  self.rows={};self.index={};self.visits=0;self.index_updates=0;self.version=0
  for k,v in rows:self.write(k,v)
 def _record(self,k,v):return k+v
 def write(self,key,value):
  k=tuple(key);v=None if value is None else tuple(value)
  if len(k)!=self.k or v is not None and len(v)!=self.v:raise ValueError('typed write')
  if any(x is None for x in k)or v is not None and any(x is None for x in v):raise ValueError('None reserved')
  old=self.rows.get(k)
  if old==v:return
  self.version+=1
  for I,D in self.index.items():
   if old is not None:
    p=project(self._record(k,old),I);D[p].remove(k);self.index_updates+=1
    if not D[p]:del D[p]
   if v is not None:
    p=project(self._record(k,v),I);D.setdefault(p,set()).add(k);self.index_updates+=1
  if v is None:self.rows.pop(k,None)
  else:self.rows[k]=v
 def get(self,key):return self.rows.get(tuple(key))
 def prepare(self,I,max_postings=None):
  """Optional reusable projection index. Named cap on map records,
  not bytes/RSS; select only if amortization/actual budget warrants."""
  I=tuple(sorted(set(fields(I,self.n))))
  if I in self.index:return 0
  if max_postings is not None and len(self.rows)>max_postings:raise Refused('projection index cap')
  D=defaultdict(set)
  for k,v in self.rows.items():D[project(self._record(k,v),I)].add(k)
  self.index[I]=dict(D);return len(self.rows)
 def select(self,bindings,output=None):
  """Any subset of key/value positions bound to actual typed
  atoms; exact set of projected rows. Multiple args can originate
  from separate previous GETs; no latent independent resampling."""
  B=dict(bindings);fields(B,self.n)
  if any(v is None for v in B.values()):return frozenset()
  out=tuple(range(self.n))if output is None else fields(output,self.n)
  if all(i in B for i in range(self.k)):
   k=tuple(B[i]for i in range(self.k));K=(k,)if k in self.rows else ()
  else:
   K=self.rows
   for I,D in self.index.items():
    if all(i in B for i in I):
     A=D.get(tuple(B[i]for i in I),())
     if len(A)<len(K):K=A
  R=set()
  for k in K:
   self.visits+=1;v=self.rows[k];r=self._record(k,v)
   if all(r[i]==x for i,x in B.items()):R.add(project(r,out))
  return frozenset(R)

@dataclass(frozen=True)
class Vector:
 sort:object
 rows:tuple
 h:int=field(init=False,repr=False,compare=False)
 def __post_init__(self):
  R=tuple(self.rows);object.__setattr__(self,'rows',R)
  if any(type(i)!=int or i<0 or x is None for i,x in R)or any(a[0]>=b[0]for a,b in zip(R,R[1:])):raise ValueError('sorted nonmissing source vector')
  object.__setattr__(self,'h',hash((self.sort,R)))
 def __hash__(self):return self.h

class Atlas:
 """Immutable actual query-opinion domain: every possible source
 invocation ID, not matched-only sites. Each op ID names a fixed
 pure source-specific function (qid,*values)->value or None.
 Reusing ID after parameter/tape/map change forbidden. Equality
 interning is source-only execution CSE, not checkpoint merging.
 """
 def __init__(self,queries,max_vectors=None,max_cached_calls=None):
  self.Q=tuple(queries);self.qset=set(self.Q)
  if any(type(i)!=int or i<0 for i in self.Q)or len(self.qset)!=len(self.Q)or tuple(sorted(self.Q))!=self.Q:raise ValueError('ordered distinct actual invocation IDs')
  self.V={};self.C={};self.cap=max_vectors;self.ccap=max_cached_calls;self.calls=0;self.hits=0;self.merges=0;self.lookups=0
  self.ops={}
 def intern(self,sort,rows):
  A=Vector(sort,tuple(sorted(((i,x)for i,x in rows if x is not None),key=lambda z:z[0])))
  if any(i not in self.qset for i,x in A.rows):raise ValueError('actual invocation ID')
  V=self.V.get(A)
  if V is not None:return V
  if self.cap is None or len(self.V)<self.cap:self.V[A]=A
  return A # exact uncached fallback, never drop state
 def _strict(self,V):
  if not V:
   for q in self.Q:yield q,()
   return
  R=[x.rows for x in V]
  if len(R)==1:
   for q,x in R[0]:yield q,(x,)
   return
  order=sorted(range(len(R)),key=lambda j:len(R[j]));small=R[order[0]]
  if not small:return
  # named per-record comparison estimate; exact binary vs merge,
  # no arbitrary architecture threshold or semantic pruning.
  seek=len(small)*sum(len(R[j]).bit_length()+1 for j in order[1:])
  sweep=len(R[order[0]])+sum(len(R[j])+len(small)for j in order[1:])
  if seek<=sweep:
   self.lookups+=1
   for q,x in small:
    A=[None]*len(R);A[order[0]]=x;ok=True
    for j in order[1:]:
     r=R[j];k=bisect_left(r,q,key=lambda t:t[0])
     if k==len(r)or r[k][0]!=q:ok=False;break
     A[j]=r[k][1]
    if ok:yield q,tuple(A)
  else:
   self.merges+=1;J=[(q,(x,))for q,x in small]
   for j in order[1:]:
    r=R[j];A=[];p=k=0
    while p<len(J)and k<len(r):
     a,V=J[p];b,w=r[k]
     if a<b:p+=1
     elif a>b:k+=1
     else:
      A.append((a,V+(w,)));p+=1;k+=1
    J=A
    if not J:return
   for q,X in J:
    A=[None]*len(R)
    for j,x in zip(order,X):A[j]=x
    yield q,tuple(A)
 def apply(self,op,V,out_sort,f,*,strict=True):
  """Actual deterministic primitive at each causal query snapshot.
  Strict default None propagation; nonstrict full actual query
  fallback permits explicit guards/empty and alternate branches.
  Function identity pinned to operation ID within an atlas."""
  V=tuple(V);spec=(f,tuple(x.sort for x in V),out_sort,strict)
  if op in self.ops and self.ops[op]!=spec:raise ValueError('mutable source operation ID')
  self.ops[op]=spec;k=op,V
  if k in self.C:self.hits+=1;return self.C[k]
  if strict:Q=self._strict(V)
  else:
   R=tuple(dict(x.rows)for x in V);Q=((q,tuple(r.get(q)for r in R))for q in self.Q)
  A=[]
  for q,args in Q:
   self.calls+=1;y=f(q,*args)
   if y is not None:A.append((q,y))
  Z=self.intern(out_sort,A)
  if self.ccap is None or len(self.C)<self.ccap:self.C[k]=Z
  return Z

@dataclass
class SparseOp:
 name:object
 inputs:tuple
 output:object
 default:object
 rows:dict

class Algebra:
 """Finite many-sorted actual primitive table family. Every omitted
 row has declared default (often distinguished missing). Initial
 observer colors for every domain value: may contain raw match,
 absence, terminal emission type, etc. Include ALL future allowed
 operation/guard/output tables; new operations invalidate quotient.
 """
 def __init__(self,domains,observations,operations):
  self.D={s:tuple(D)for s,D in domains.items()};self.S={s:set(D)for s,D in self.D.items()}
  if any(len(self.S[s])!=len(D)or not D for s,D in self.D.items()):raise ValueError('finite distinct nonempty sort')
  self.O={s:dict(observations[s])for s in self.D}
  if any(set(self.O[s])!=self.S[s]for s in self.D):raise ValueError('observations cover complete domain')
  self.F={}
  for op in operations:
   if op.name in self.F or op.default not in self.S[op.output]:raise ValueError('operation/default')
   I=tuple(op.inputs);R={}
   for X,y in op.rows.items():
    X=tuple(X)
    if len(X)!=len(I)or any(x not in self.S[s]for x,s in zip(X,I))or y not in self.S[op.output]:raise ValueError('typed complete sparse row')
    if y!=op.default:R[X]=y
   self.F[op.name]=SparseOp(op.name,I,op.output,op.default,R)
  self.named=sum(len(D)for D in self.D.values())+sum(len(op.rows)*max(1,len(op.inputs))for op in self.F.values())
 def eval(self,op,X):
  f=self.F[op];X=tuple(X)
  if len(X)!=len(f.inputs)or any(x not in self.S[s]for x,s in zip(X,f.inputs)):raise ValueError('typed args')
  return f.rows.get(X,f.default)
 def _partition(self,keys):
  C={};counts={}
  for s,D in self.D.items():
   U={};P=C[s]={}
   for a in D:
    k=keys[s][a]
    if k not in U:U[k]=len(U)
    P[a]=U[k]
   counts[s]=len(U)
  return C,counts
 def refine(self,max_work=None):
  """Coarsest observer-respecting multi-argument congruence, using
  sparse unary translations, not all domain Cartesian tuples.
  Refusal returns no quotient; exact vector fallback remains."""
  C,c=self._partition(self.O);work=0;rounds=0
  unit=self.named
  while True:
   if max_work is not None and work+unit>max_work:raise Refused('congruence named work cap')
   work+=unit;P={s:defaultdict(set)for s in self.D}
   for name,f in self.F.items():
    z=C[f.output][f.default]
    for X,y in f.rows.items():
     v=C[f.output][y]
     if v==z:continue
     for i,(s,x)in enumerate(zip(f.inputs,X)):
      P[s][x].add((name,i,X[:i]+X[i+1:],v))
   K={s:{x:(C[s][x],frozenset(P[s].get(x,())))for x in D}for s,D in self.D.items()}
   H,d=self._partition(K);rounds+=1
   if c==d:return Quotient(self,H,d,rounds,work)
   C,c=H,d

class Quotient:
 def __init__(self,A,C,counts,rounds,work):
  self.A=A;self.classes=C;self.counts=counts;self.rounds=rounds;self.work=work;self.F={};self.O={}
  for s,D in A.D.items():
   R=self.O[s]={}
   for x in D:R[C[s][x]]=A.O[s][x]
  for name,f in A.F.items():
   d=C[f.output][f.default];R={}
   for X,y in f.rows.items():
    Y=tuple(C[s][x]for s,x in zip(f.inputs,X));v=C[f.output][y]
    if v!=d:
     if Y in R and R[Y]!=v:raise AssertionError('congruence')
     R[Y]=v
   self.F[name]=SparseOp(name,f.inputs,f.output,d,R)
 def eval(self,op,X):
  f=self.F[op];X=tuple(X)
  if len(X)!=len(f.inputs)or any(type(a)!=int or not 0<=a<self.counts[s]for a,s in zip(X,f.inputs)):raise ValueError('typed class args')
  return f.rows.get(X,f.default)

