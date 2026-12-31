"""Learn an unknown commutative operation's representation from opaque
observed input/output symbols: universal commutative monoid presentation,
and its cancellative abelian-group quotient. No numeral decoding or
arithmetic primitive labels. Partial prediction has explicit unknown.
"""
from dataclasses import dataclass
from collections import Counter,deque
from itertools import combinations
from time import perf_counter
from math import prod
from functools import cached_property
from raw_lexical_odds import put,get
from raw_record_schema import field,readfield

def vec(C,seq):
 assert C>0
 a=[0]*C
 for i in seq:
  if not 0<=i<C:raise ValueError("opaque atom out of domain")
  a[i]+=1
 return tuple(a)
def sub(a,b):return tuple(x-y for x,y in zip(a,b))
def add(a,b):return tuple(x+y for x,y in zip(a,b))
def leq(a,b):return all(x<=y for x,y in zip(a,b))
def key(a):return sum(a),a # global degree-lex well-order, multiplication-compatible

def orient(a,b):
 if a==b:return None
 return (a,b)if key(a)>key(b)else(b,a)
def NF(a,R,deadline=float('inf')):
 while True:
  if perf_counter()>=deadline:raise TimeoutError('normal form')
  r=next(((u,v)for u,v in R if leq(u,a)),None)
  if r is None:return a
  a=add(sub(a,r[0]),r[1])

def relations(C,observations):
 return tuple(sorted(set((vec(C,x),vec(C,(y,)))for x,y in observations)))

@dataclass(frozen=True)
class Monoid:
 C:int
 rules:tuple
 def encode(self):
  w=b'NMO1'+put(self.C)+put(len(self.rules))
  for a,b in self.rules:
   for v in (a,b):
    t=[(i,n)for i,n in enumerate(v)if n];w+=put(len(t))+b''.join(put(i)+put(n)for i,n in t)
  return w
 @classmethod
 def read(cls,w):
  assert w[:4]==b'NMO1';C,k=get(w,4);n,k=get(w,k);R=[]
  for _ in range(n):
   Q=[]
   for j in range(2):
    a=[0]*C;t,k=get(w,k);last=-1
    for i in range(t):u,k=get(w,k);v,k=get(w,k);assert last<u<C and v>0;last=u;a[u]=v
    Q.append(tuple(a))
   assert orient(*Q)==tuple(Q);R.append(tuple(Q))
  m=cls(C,tuple(R));assert m.encode()==w and k==len(w);return m
 @cached_property
 def label_lookup(self):
  A=[NF(vec(self.C,(i,)),self.rules)for i in range(self.C)];return {x:i for i,x in enumerate(A)}if len(set(A))==self.C else None
 def predict(self,X):
  D=self.label_lookup;return None if D is None else D.get(NF(vec(self.C,X),self.rules))

def complete_monoid(C,obs,deadline):
 # No cancellation assumption. Every added equality is entailed. A
 # completed critical-pair system is a commutative Gröbner basis over
 # pure differences; an unfinished system remains sound but incomplete.
 t=perf_counter();R=[];Q=deque(relations(C,obs));checks=0
 try:
  while Q:
   if perf_counter()>=deadline:raise TimeoutError('completion')
   a,b=Q.popleft();u,v=NF(a,R,deadline),NF(b,R,deadline);r=orient(u,v);checks+=1
   if r is None:continue
   # Reduce the original equations and critical pairs by the currently
   # accumulated rules; new leading monomial not divisible by any old
   # leading monomial. No deletion, hence Dickson termination.
   for s in R:
    c=tuple(max(x,y)for x,y in zip(r[0],s[0]));Q.append((add(sub(c,r[0]),r[1]),add(sub(c,s[0]),s[1])))
   R.append(r)
   # Any public collision is sound impossibility for this exact monoid
   # hypothesis. Detection avoids spending on doomed completions.
   A=[NF(vec(C,(i,)),R,deadline)for i in range(C)]
   if len(set(A))<C:
    return None,dict(status='certified collision',rules=len(R),checks=checks,seconds=perf_counter()-t)
 except TimeoutError:
  return None,dict(status='unresolved resource limit',rules=len(R),checks=checks,pending=len(Q),seconds=perf_counter()-t)
 M=Monoid(C,tuple(sorted(R,key=lambda z:key(z[0]),reverse=True)));assert M.label_lookup is not None
 assert all(M.predict(x)==y for x,y in obs)
 return M,dict(status='complete exact congruence',rules=len(R),checks=checks,bytes=len(M.encode()),seconds=perf_counter()-t)

@dataclass(frozen=True)
class Group:
 moduli:tuple
 A:tuple
 def encode(self):
  C=len(self.A);d=len(self.moduli);w=b'NAG1'+put(C)+put(d)+b''.join(put(m)for m in self.moduli)
  for x in self.A:
   assert len(x)==d
   w+=b''.join(put(t)for t in x)
  return w
 @classmethod
 def read(cls,w):
  assert w[:4]==b'NAG1';C,k=get(w,4);d,k=get(w,k);D=[];A=[]
  for _ in range(d):v,k=get(w,k);assert v>=2;D.append(v)
  for _ in range(C):
   V=[]
   for z in D:v,k=get(w,k);assert 0<=v<z;V.append(v)
   A.append(tuple(V))
  x=cls(tuple(D),tuple(A));assert len(set(A))==C and k==len(w)and x.encode()==w;return x
 def predict(self,X):
  t=tuple(sum(self.A[i][j]for i in X)%m for j,m in enumerate(self.moduli));return self.A.index(t)if t in self.A else None
 @property
 def total(self):
  # A finite nonempty subset closed under + is a subgroup; then any
  # nonempty finite arity is closed, not just observed arities.
  S=set(self.A);return all(tuple((a+b)%m for a,b,m in zip(x,y,self.moduli))in S for x in S for y in S)

def learn_group(C,obs):
 from sympy import Matrix,ZZ
 from sympy.polys.matrices import DomainMatrix
 from sympy.polys.matrices.normalforms import smith_normal_decomp
 t=perf_counter();Q=relations(C,obs);cols=[sub(a,b)for a,b in Q]
 if not cols:
  return None,dict(status='no observed equations')
 R=DomainMatrix.from_Matrix(Matrix(C,len(cols),lambda i,j:cols[j][i])).convert_to(ZZ)
 D,U,V=smith_normal_decomp(R);assert U*R*V==D
 E=U.to_Matrix();d=D.to_Matrix();mods=[];coords=[];free=0;torsion=[]
 for j in range(C):
  z=abs(int(d[j,j]))if j<min(d.shape)else 0;v=[int(E[j,i])for i in range(C)]
  if z==1:continue
  if z==0:
   # Finite separation on actual finite public alphabet; no target
   # modulus. Preserve all nonzero differences in the free coordinate.
   free+=1;z=max(v)-min(v)+1
   if z<2:continue
  else:torsion.append(z)
  mods.append(z);coords.append([x%z for x in v])
 images=tuple(tuple(v[i]for v in coords)for i in range(C))
 if len(set(images))!=C:
  bad=next((i,j)for i,j in combinations(range(C),2)if images[i]==images[j]);return None,dict(status='certified abelian group collision',collision=bad,torsion=torsion,free=free,seconds=perf_counter()-t)
 M=Group(tuple(mods),images);assert all(M.predict(x)==y for x,y in obs)
 return M,dict(status='finite-group partial embedding',torsion=torsion,free=free,moduli=mods,cardinality=prod(mods),total=M.total,bytes=len(M.encode()),seconds=perf_counter()-t)

if __name__=='__main__':
 # Generic algebra controls, no actual corpus. Relabel finite group and
 # semilattice arbitrarily; verify observation relations, full table.
 A=(2,0,3,1);C=len(A);U=[((i,j),A.index((A[i]+A[j])%C))for i in range(C)for j in range(C)]
 G,stat=learn_group(C,U);assert G.total and all(G.predict(x)==y for x,y in U)and Group.read(G.encode())==G
 V=[((i,j),A.index(min(A[i],A[j])))for i in range(C)for j in range(C)];G,bad=learn_group(C,V);assert G is None and bad['status'].startswith('certified');M,stat=complete_monoid(C,V,perf_counter()+3);assert M and all(M.predict(x)==y for x,y in V)and Monoid.read(M.encode())==M
 # Non-associativity certificate in general: left fold of observed
 # (a,b)=c, (c,d)=e, (b,d)=f, (a,f)=g forces e=g.
 Q=[((0,1),2),((2,3),4),((1,3),5),((0,5),6)];M,stat=complete_monoid(7,Q,perf_counter()+3);assert M is None and stat['status']=='certified collision'
 print('PASS universal quotient controls',stat)
