"""Input-adaptive implicit polynomial feature orbit basis, exact kernel and
relative position without constructing symmetric tensors. On basis cap,
preserve aggregate state and retain only out-of-basis keys in direct cache.
"""
from equivariant_streaming_attention import F,poly_degree,poly_exp,feature_dim
from rational_positional_shift import dot,mv,metric
from signed_hankel_native import mm,tr,spd
from collections import deque

class Cap(Exception):pass
class OrbitBasis:
 def __init__(self,U,G,degree,cap):
  self.U=U;self.G=G;self.p=degree;self.cap=cap;self.V=[];self.I=();self.T=()
 def kernel(self,x,y):return poly_exp(metric(self.G,x,y),self.p)
 def coords(self,x):
  v=tuple(self.kernel(u,x)for u in self.V);c=mv(self.I,v)
  residual=self.kernel(x,x)-dot(c,v)
  if residual<0:raise AssertionError('PSD kernel')
  return c,residual
 def add(self,x):
  v=tuple(self.kernel(u,x)for u in self.V);c=mv(self.I,v);r=self.kernel(x,x)-dot(c,v)
  if r==0:return False
  if r<0:raise AssertionError('PSD')
  if len(self.V)>=self.cap:raise Cap()
  n=len(self.V);J=tuple(tuple(self.I[i][j]+c[i]*c[j]/r for j in range(n))+(-c[i]/r,)for i in range(n))
  self.I=J+(tuple(-u/r for u in c)+(1/r,),);self.V.append(x)
  return True
 def extend(self,x):
  # Transactional proposed extension; no old state discarded on capacity.
  n=len(self.V);I=self.I
  try:
   if not self.add(x):return True,False
   Q=deque(self.V[n:])
   while Q:
    u=mv(self.U,Q.popleft())
    if self.add(u):Q.append(u)
   C=[]
   for u in self.V:
    c,r=self.coords(mv(self.U,u));assert r==0;C.append(c)
   self.T=tuple(zip(*C));return True,True
  except Cap:
   self.V=self.V[:n];self.I=I;return False,False

class ImplicitAttention:
 def __init__(self,U,G,Q2,K2,R,eps,vocab,max_basis=None,max_direct=None):
  U=tuple(tuple(map(F,r))for r in U);G=tuple(tuple(map(F,r))for r in G);d=len(G)
  self.U=U;self.G=G;self.Q2=F(Q2);self.K2=F(K2);R=F(R);self.vocab=vocab
  self.p,self.rel_error=poly_degree(R,eps);self.D=feature_dim(d,self.p)
  if d<1 or vocab<1 or self.Q2<0 or self.K2<0 or R*R<self.Q2*self.K2 or not spd(G)or mm(mm(tr(U),G),U)!=G:raise ValueError('contract')
  self.cap=self.D if max_basis is None else min(self.D,max_basis)
  if self.cap<0 or max_direct is not None and max_direct<0:raise ValueError('capacity')
  self.B=OrbitBasis(U,G,self.p,self.cap);self.S=[];self.direct=[];self.max_direct=max_direct;self.n=0
 def append(self,k,v):
  k=tuple(map(F,k));v=tuple(map(F,v))
  if len(k)!=len(self.G)or len(v)!=self.vocab or min(v)<0 or sum(v)!=1 or metric(self.G,k,k)>self.K2:raise ValueError('key/value')
  ok,expanded=self.B.extend(k)
  if not ok and self.max_direct is not None and len(self.direct)>=self.max_direct:raise Cap('direct cache capacity')
  m=len(self.B.V)
  if expanded:self.S+= [(F(0),)*self.vocab for _ in range(m-len(self.S))]
  self.S=[tuple(sum(a*self.S[i][j]for i,a in enumerate(row))for j in range(self.vocab))for row in self.B.T]
  if ok:
   c,r=self.B.coords(k);assert r==0
   self.S=[tuple(a+b*u for a,u in zip(row,v))for row,b in zip(self.S,c)]
  else:self.direct.append((self.n,k,v))
  self.n+=1
 def read(self,q):
  q=tuple(map(F,q))
  if len(q)!=len(self.G)or metric(self.G,q,q)>self.Q2:raise ValueError('query')
  if not self.n:return None
  w=tuple(self.B.kernel(q,u)for u in self.B.V)
  z=[sum(a*self.S[i][j]for i,a in enumerate(w))for j in range(self.vocab)]
  for t,k,v in self.direct:
   for _ in range(self.n-1-t):k=mv(self.U,k)
   a=self.B.kernel(q,k);z=[b+a*u for b,u in zip(z,v)]
  assert all(a>=0 for a in z)and sum(z)>0
  return tuple(a/sum(z)for a in z)

class QuantizedImplicitAttention(ImplicitAttention):
 """Uniform TV relative to exact polynomial attention, fixed fractional
 precision per current feature basis, logarithmically growing integer range.
 Basis embeddings preserve RKHS metric; direct residuals are exact.
 """
 def __init__(self,*args,round_tv,**kw):
  self.round_tv=F(round_tv)
  if not 0<self.round_tv<1:raise ValueError('TV contract')
  # R is positional arg index4 in base, or keyword; store exact margin.
  R=F(args[4]if len(args)>4 else kw['R'])
  super().__init__(*args,**kw)
  from equivariant_streaming_attention import ceilq
  self.mu=(1-self.rel_error)*F(2)**(-ceilq(F(3,2)*R));self.precision=0
 def append(self,k,v):
  super().append(k,v)
  m=len(self.B.V)
  if not m:return
  from adaptive_signed_precision import ceil_log2,round_dyadic
  trace=sum(self.B.kernel(u,u)for u in self.B.V);Q2=poly_exp(self.Q2,self.p)
  q=F(self.vocab*self.vocab*m)*trace*Q2/(4*self.mu*self.mu*self.round_tv*self.round_tv)
  self.precision=max(0,(ceil_log2(q)+1)//2)
  self.S=[tuple(round_dyadic(x,self.precision)for x in r)for r in self.S]
 def read(self,q):
  q=tuple(map(F,q))
  if len(q)!=len(self.G)or metric(self.G,q,q)>self.Q2:raise ValueError('query')
  if not self.n:return None
  w=tuple(self.B.kernel(q,u)for u in self.B.V)
  z=[sum(a*self.S[i][j]for i,a in enumerate(w))for j in range(self.vocab)]
  for t,k,v in self.direct:
   for _ in range(self.n-1-t):k=mv(self.U,k)
   a=self.B.kernel(q,k);z=[b+a*u for b,u in zip(z,v)]
  z=[max(F(0),a)for a in z];assert sum(z)>0
  return tuple(a/sum(z)for a in z)
