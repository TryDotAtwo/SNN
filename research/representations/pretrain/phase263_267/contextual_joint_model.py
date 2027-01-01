"""Actual proper joint contextual operation model JQC1.
Fixed relative accepted JQG2 expert weights, new causal contextual
witness law, original JML empty fallback, proper old/answer literal rows.
No analysis colors or source examples in checkpoint.
"""
from fractions import Fraction as F
from causal_native_package import Reader,finish,u,blob
from phase234_query_library import decode
from phase194_joint_local import read_local
from contextual_join_recipe import Keys,ContextRecipe,ContextView,wire as cwire,read as cread
from raw_typed_answer import compact_answer_wire,compact_answer_read
from latent_relation_head_fit import primitive
from latent_relation_head import NEUTRAL
from joint_key_head import Point
from joint_latent_parse import Refused

class Model:
 def __init__(self,base,K,R,a,rows=()):
  self.base=bytes(base);self.old,self.bank,self.G,self.D,self.w=decode(self.base)
  self.K=K;self.R=R;self.X=R.execute(K);self.a=F(a);self.rows=tuple(sorted(rows))
  if not 0<self.a<1 or K.schema.G.wire()!=self.G.wire()or K.schema.bank.wire()!=self.bank.wire() or R.mode and self.rows:raise ValueError('actual matching contextual model and old reserve')
  _,A=read_local(self.old);self.B=A[-1]if isinstance(A,tuple)else A;self.answers=self.B.answers
  if len(dict(self.rows))!=len(self.rows)or any(type(c)is not bytes or r==NEUTRAL or any(i>=len(self.answers)for i,t in r.extra)for c,r in self.rows):raise ValueError('actual distinct nonneutral contextual answer rows')
  self.H=dict(self.rows);self.answer_index={w:i for i,w in enumerate(self.answers)}
 def wire(self):
  return b'JQC1'+blob(self.base)+blob(cwire(self.K,self.R))+u(self.a.numerator)+u(self.a.denominator)+u(len(self.rows))+b''.join(blob(c)+blob(compact_answer_wire(r,len(self.answers)))for c,r in self.rows)
 @classmethod
 def read(cls,w):
  S=Reader(w)
  if S.raw(4)!=b'JQC1':raise ValueError('actual contextual full checkpoint')
  base=S.blob();old,bank,G,D,t=decode(base);K,R=cread(S.blob(),G,bank);a=F(S.uint(),S.uint());_,A=read_local(old);B=A[-1]if isinstance(A,tuple)else A
  H=[]
  for _ in range(S.uint()):
   c=S.blob();b=S.blob();Z=Reader(b);r=compact_answer_read(Z,len(B.answers));finish(Z,compact_answer_wire(r,len(B.answers)));H.append((c,r))
  M=cls(base,K,R,a,H);finish(S,M.wire());return M
 @classmethod
 def build(cls,base,K,R,P):
  if not P.rate:return base
  if not 0<P.rate<1:raise Refused('actual positive old mixture reserve')
  H=[]
  for c,w in P.rows:
   q=tuple(x/P.rate for x in w)
   if q[0]<=0:raise Refused('actual positive old-answer reserve')
   r=primitive(q)
   if r!=NEUTRAL:H.append((c,r))
  return cls(base,K,R,P.rate,H).wire()
 def ratio(self,V,q,y,bx,cur,by,*,W=None,cache_cells=0):
  """independent decoded proper query and joint targets, directed old masses.
  by actual old answer target, y raw actual observed answer.
  """
  a=self.a;b=tuple(map(F,bx));p=tuple(map(F,cur));B=F(by)
  if not 0<B<=1 or not 0<b[0]<=b[1]<=1 or not 0<p[0]<=p[1]<=1:raise ValueError('actual aligned target probabilities')
  with ContextView(V,self.K,W=W,cache_cells=cache_cells)as C:
   if self.R.mode:
    n,h,_=self.X.counts(C,q)
    A=F(h,n)if n else None;J=A*B if n else None
   else:
    Z=self.X.class_counts(C,q);n=sum(n for c,n,h in Z);h=sum(h for c,n,h in Z)
    A=F(h,n)if n else None
    J=sum((F(h,n)*((F(self.H[c].reserve,self.H[c].total)*B)+F(dict(self.H[c].extra).get(self.answer_index.get(y),0),self.H[c].total) if c in self.H else B)for c,_,h in Z),F(0))if n else None
  if not n:
   r=(1-a+a*b[0]/p[1],1-a+a*b[1]/p[0]);return r,r
  return ((1-a+a*J/(p[1]*B),1-a+a*J/(p[0]*B)),(1-a+a*A/p[1],1-a+a*A/p[0]))
