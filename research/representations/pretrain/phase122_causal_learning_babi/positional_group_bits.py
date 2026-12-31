"""Exact group-action positional kernel realization and bit-growth certificate.
No data or learned architecture fit. Rational finite-dimensional coordinates,
actual invertible action generators, all-group words. Named caps only.
"""
from fractions import Fraction as F
from math import lcm,comb
from collections import deque
from dataclasses import dataclass

class Refused(RuntimeError):pass
class Meter:
 def __init__(self,cap=None):self.cap=cap;self.work=0
 def charge(self,n):
  if n<0:raise ValueError('work')
  if self.cap is not None and self.work+n>self.cap:raise Refused('named work cap')
  self.work+=n

def vec(v):return tuple(F(x)for x in v)
def mat(A):
 A=tuple(map(vec,A))
 if A and any(len(r)!=len(A[0])for r in A):raise ValueError('matrix shape')
 return A
def ident(d):return tuple(tuple(F(i==j)for j in range(d))for i in range(d))
def tr(A):return sum((A[i][i]for i in range(len(A))),F(0))
def flat(A):return tuple(x for r in A for x in r)
def dot(a,b):
 if len(a)!=len(b):raise ValueError('dot shape')
 return sum((x*y for x,y in zip(a,b)),F(0))
def mv(A,x):return tuple(dot(r,x)for r in A)
def rm(x,A):
 if len(x)!=len(A):raise ValueError('row shape')
 return tuple(dot(x,c)for c in zip(*A)) if A else ()
def mm(A,B):
 if not A:return ()
 if len(A[0])!=len(B):raise ValueError('matrix product')
 return tuple(rm(a,B)for a in A)
def minus(A,B):return tuple(tuple(x-y for x,y in zip(a,b))for a,b in zip(A,B))
def addvec(a,b):return tuple(x+y for x,y in zip(a,b))
def scalevec(a,k):return tuple(x*k for x in a)
def inv(A):
 d=len(A)
 if any(len(r)!=d for r in A):raise ValueError('square')
 R=[list(a+b)for a,b in zip(A,ident(d))]
 for i in range(d):
  j=next((j for j in range(i,d)if R[j][i]),None)
  if j is None:raise ValueError('invertible group action required')
  R[i],R[j]=R[j],R[i];x=R[i][i];R[i]=[v/x for v in R[i]]
  for j in range(d):
   if j==i:continue
   x=R[j][i]
   if x:R[j]=[v-x*w for v,w in zip(R[j],R[i])]
 return tuple(tuple(r[d:])for r in R)
def norm(A):return max((sum(map(abs,r),F(0))for r in A),default=F(0))
def denom(rows):
 z=1
 for row in rows:
  for x in row:z=lcm(z,x.denominator)
 return z

class Span:
 """Actual rational basis with expansion in original vectors,
 not normalized pivot labels. Each pivot row exact."""
 def __init__(self,n,meter=None):
  self.n=n;self.M=Meter()if meter is None else meter;self.v=[];self.label=[];self.p=[]
 def reduce(self,x):
  x=list(vec(x))
  if len(x)!=self.n:raise ValueError('span dimension')
  C=[F(0)]*len(self.v)
  for j,row,coeff in self.p:
   k=x[j];self.M.charge(1)
   if k:
    self.M.charge(self.n+len(coeff));x=[a-k*b for a,b in zip(x,row)]
    for i,c in enumerate(coeff):C[i]+=k*c
  return tuple(x),tuple(C)
 def add(self,x,label=None):
  x=vec(x);r,C=self.reduce(x)
  j=next((i for i,v in enumerate(r)if v),None)
  if j is None:return False
  a=r[j];R=tuple(v/a for v in r);D=tuple(-v/a for v in C)+(1/a,)
  self.p.append((j,R,D));self.v.append(x);self.label.append(label);return True
 def coeff(self,x):
  r,C=self.reduce(x)
  if any(r):raise ValueError('outside actual span')
  return C

def close_span(initial,actions,dim,meter):
 """A finite vector-generated invariant closure of actual
 vectors; retain basis witness words."""
 B=Span(dim,meter)
 for x,l in initial:B.add(x,(l,()))
 i=0
 while i<len(B.v):
  x=B.v[i];l,w=B.label[i]
  for j,g in enumerate(actions):B.add(g(x),(l,w+(j,)))
  i+=1
 return B

@dataclass(frozen=True)
class Realization:
 actions:tuple
 insertions:tuple
 queries:tuple
 d:int

def minimize(actions,insertions,queries,max_work=None):
 """Reachable/observable quotient of actual finite rational
 positional matrix coefficients. Chronological A_s acts left.
 Exact all offered future queries, not arbitrary unseen query
 family. Caller specifies actual full query span."""
 M=Meter(max_work);A=tuple(map(mat,actions));B=tuple(map(vec,insertions));C=tuple(map(vec,queries))
 d=len(A[0])if A else len(B[0])if B else len(C[0])if C else 0
 if any(len(g)!=d or any(len(r)!=d for r in g)for g in A)or any(len(x)!=d for x in B+C):raise ValueError('realization shape')
 # Supplied group action invertible; reachable span invariant
 # under finite-dimensional restriction, hence inverse too.
 for g in A:M.charge(d**3);inv(g)
 def left(g):
  def f(x):M.charge(d*d);return mv(g,x)
  return f
 R=close_span(((b,i)for i,b in enumerate(B)),tuple(left(g)for g in A),d,M);r=len(R.v)
 if not r:return Realization(tuple(()for _ in A),tuple(()for _ in B),tuple(()for _ in C),0)
 G=[]
 for a in A:
  cols=tuple(R.coeff(mv(a,v))for v in R.v);G.append(tuple(zip(*cols)))
 U=tuple(R.coeff(b)for b in B);V=tuple(tuple(dot(c,b)for b in R.v)for c in C)
 def right(g):
  def f(x):M.charge(r*r);return rm(x,g)
  return f
 O=close_span(((c,i)for i,c in enumerate(V)),tuple(right(g)for g in G),r,M);o=len(O.v)
 if not o:return Realization(tuple(()for _ in A),tuple(()for _ in B),tuple(()for _ in C),0)
 H=tuple(tuple(O.coeff(rm(c,a))for c in O.v)for a in G)
 X=tuple(mv(tuple(O.v),b)for b in U);Y=tuple(O.coeff(c)for c in V)
 return Realization(H,X,Y,o)

def realization_step(model,state,action=None,insert=None,value=1):
 D,N=state
 if action is not None:
  A=model.actions[action];D=mv(A,D);N=mv(A,N)
 if insert is not None:
  b=model.insertions[insert];D=addvec(D,b);N=addvec(N,scalevec(b,F(value)))
 return D,N
def read(model,state,q,reserve=F(1),reserve_value=F(0)):
 D,N=state;c=model.queries[q];z=F(reserve)+dot(c,D)
 if z<=0:raise ValueError('proper positive reserve/weight contract')
 return (F(reserve)*F(reserve_value)+dot(c,N))/z

@dataclass
class Certificate:
 status:str
 d:int
 group_generators:tuple
 basis:tuple
 basis_words:tuple
 states:tuple
 representatives:tuple
 transitions:tuple
 work:int
 witness:object=None
 trace:object=None

def group_certificate(generators,max_states=None,max_work=None,include_inverses=True):
 """Exact bounded-integer trace fingerprint quotient.
 If include_inverses False, inspect positive monoid. Since
 generators invertible and algebra spans their inverses,
 finite closure also certifies generated GROUP; bad witness
 then uses only originally admitted positive generators.
 Matrix words multiply in written order (reverse chronology).
 """
 M=Meter(max_work);A=tuple(map(mat,generators));d=len(A[0])if A else 0
 if any(len(g)!=d or any(len(r)!=d for r in g)for g in A):raise ValueError('group square actions')
 # If no generators, identity group dimension is external;
 # a supplied identity generator covers positive d.
 G=list(A)
 if not d:return Certificate('quasi-unipotent',0,tuple(G),(),(),((),),((),),(tuple(0 for _ in G),),M.work)
 try:
  for g in A:
   M.charge(d**3);v=inv(g)
   if include_inverses and v not in G:G.append(v)
  G=tuple(G);I=ident(d);B=Span(d*d,M);B.add(flat(I),())
  R=[I];i=0
  while i<len(R):
   X=R[i];w=B.label[i]
   for s,g in enumerate(G):
    M.charge(d**3);Y=mm(X,g)
    if B.add(flat(Y),w+(s,)):R.append(Y)
   i+=1
  # Fingerprint f_g[j]=tr(g B_j), update coefficients from
  # S B_j. Actual basis elements themselves are group words.
  L=[]
  for g in G:
   C=[]
   for X in R:M.charge(d**3);C.append(B.coeff(flat(mm(g,X))))
   L.append(tuple(C))
  t0=tuple(map(tr,R));states=[t0];id={t0:0};rep=[I];words=[()];edges=[];i=0
  while i<len(states):
   t=states[i];w=words[i]
   for j,x in enumerate(t):
    if x.denominator!=1 or abs(x)>d:
     return Certificate('non-quasi-unipotent',d,G,tuple(R),tuple(B.label),tuple(states),tuple(rep),tuple(edges),M.work,w+B.label[j],x)
   if max_states is not None and len(states)>max_states:raise Refused('trace quotient state cap')
   row=[]
   for s,C in enumerate(L):
    M.charge(len(R)**2);u=tuple(dot(t,c)for c in C)
    j=id.get(u)
    if j is None:
     # Bad coordinate gives actual witness even before retain.
     k=next((k for k,x in enumerate(u)if x.denominator!=1 or abs(x)>d),None)
     if k is not None:return Certificate('non-quasi-unipotent',d,G,tuple(R),tuple(B.label),tuple(states),tuple(rep),tuple(edges),M.work,w+(s,)+B.label[k],u[k])
     if max_states is not None and len(states)>=max_states:raise Refused('trace quotient state cap')
     M.charge(d**3);j=len(states);id[u]=j;states.append(u);rep.append(mm(rep[i],G[s]));words.append(w+(s,))
    row.append(j)
   edges.append(tuple(row));i+=1
  return Certificate('quasi-unipotent',d,G,tuple(R),tuple(B.label),tuple(states),tuple(rep),tuple(edges),M.work)
 except Refused as e:
  return Certificate('unresolved',d,tuple(G),tuple(R)if 'R'in locals()else (),tuple(B.label)if 'B'in locals()else (),(),(),(),M.work,str(e))

@dataclass(frozen=True)
class Bound:
 """Explicit fixed denominator and polynomial coordinate bound
 from actual finite trace quotient representatives/factors."""
 d:int
 rep_denom:int
 radical_denom:int
 insert_denom:int
 rep_norm:F
 radical_norm:F
 insert_norm:F
 @property
 def state_denom(self):return self.insert_denom*self.rep_denom*self.radical_denom**max(0,self.d-1)
 def product(self,T):
  if type(T)!=int or T<0:raise ValueError('actual length')
  return self.rep_norm*sum((F(comb(T,k))*self.radical_norm**k for k in range(min(T,max(0,self.d-1))+1)),F(0))
 def coordinates(self,T,insertions=None):
  n=T if insertions is None else insertions
  if type(n)!=int or n<0:raise ValueError('insertions')
  u=self.state_denom*self.product(T)*self.insert_norm*n
  v=(u.numerator+u.denominator-1)//u.denominator
  return dict(denominator=self.state_denom,scaled_abs_bound=v,signed_bits=v.bit_length()+1)

def polynomial_bound(cert,insertions,max_work=None):
 """Schreier factors from exact trace quotient; each factor I+N
 in trace radical. All products of d radical elements vanish
 (trace power nilpotence + Engel), denominators bounded as
 polynomial expansion. No numerical eigenvalue threshold."""
 if cert.status!='quasi-unipotent':raise ValueError('closed quotient required')
 d=cert.d;M=Meter(max_work);R=cert.representatives;G=cert.group_generators
 P=tuple(inv(r)for r in R);Dn=1;Cn=F(0);I=ident(d)
 for i,r in enumerate(R):
  for s,g in enumerate(G):
   M.charge(2*d**3);j=cert.transitions[i][s];x=minus(mm(mm(r,g),P[j]),I)
   # Actual certificate; x in trace radical (all basis probes).
   for a in cert.basis:M.charge(d**3);assert tr(mm(x,a))==0
   Dn=lcm(Dn,denom(x));Cn=max(Cn,norm(x))
 B=tuple(map(vec,insertions))
 if any(len(x)!=d for x in B):raise ValueError('insertion dimension')
 Dr=lcm(*(denom(r)for r in R));Cr=max(map(norm,R),default=F(0))
 Db=denom(B);Cb=max((max(map(abs,b),default=F(0))for b in B),default=F(0))
 return Bound(d,Dr,Dn,Db,Cr,Cn,Cb)

def ceil_log_grid(x):
 """Least p>=0 with 2^-p <= positive exact rational x."""
 x=F(x)
 if x<=0:raise ValueError('positive precision')
 if x>=1:return 0
 q=(x.denominator+x.numerator-1)//x.numerator
 return (q-1).bit_length()
def taylor_menu(logit_bound,relative_error,max_degree=None):
 """Uniform relative-error certificate for exp(s), |s|<=C.
 Uses simple rational exp upper U=4^ceil C; tighter directed
 bounds may reduce actual degree. No observed corpus."""
 C=F(logit_bound);e=F(relative_error)
 if C<0 or not 0<e<1:raise ValueError('bounded exponential')
 U=1<<(2*((C.numerator+C.denominator-1)//C.denominator));j=1;term=C
 while U*U*term>e:
  if max_degree is not None and j>max_degree:raise Refused('feature degree cap')
  j+=1;term*=C/j
 m=j-1
 if max_degree is not None and m>max_degree:raise Refused('feature degree cap')
 return dict(degree=m,weight_lower=F(1,U),relative_error=e,tail_bound=U*term)
@dataclass(frozen=True)
class ApproxBudget:
 """Summable dyadic-precision budget for orthogonal finite
 tensor feature recurrence, with arbitrary sparse insert schedule.
 Coordinates and actual matrix/feature approximation provider
 must certify requested errors; this class does not approximate
 transcendental rotations by itself.
 """
 dim:int
 B:F
 C:F
 E:F
 matrix_total:F
 insert_error:F
 round_total:F
 query_error:F
 dot_error:F
 def step(self,t):
  if type(t)!=int or t<1:raise ValueError('actual update time')
  eta=self.matrix_total/(t*(t+1));rho=self.round_total/(t*(t+1))
  return dict(matrix_op_error=eta,state_round_error=rho,matrix_grid_bits=ceil_log_grid(eta/self.dim),state_grid_bits=ceil_log_grid(rho/self.dim))
 def state_bits(self,t,n):
  if type(n)!=int or n<0:raise ValueError('insertions')
  p=self.step(t)['state_grid_bits'];v=(self.B*n+self.E*(n+1))*(1<<p)
  u=(v.numerator+v.denominator-1)//v.denominator
  return u.bit_length()+1
def approximate_budget(dim,insert_norm,query_norm,weight_lower,reserve_min,output_error):
 """Split required output tolerance into uniform positive kernel
 approximation and recurrent finite-arithmetic error. Rational
 conservative norm budgets, all horizons by telescoping schedule."""
 B,C,L,r,e=map(F,(insert_norm,query_norm,weight_lower,reserve_min,output_error))
 if type(dim)!=int or dim<1 or min(B,C,L,r)<=0 or not 0<e<1:raise ValueError('actual positive bounds')
 k=e/(2+e);a=k/2;tau=a*min(L,r);E=tau/(4*(C+1));A=min(F(1),E/(9*max(B,F(1))))
 return ApproxBudget(dim,B,C,E,A,E/9,E/9,min(F(1),tau/(4*(B+1))),tau/4),k/2

