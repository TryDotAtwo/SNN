"""Matrix-free exact raw neutral opportunity operator for joint attention
query/key feature birth. Uses only causal observed key/value histories and
fixed positive base target probabilities. No backprop or dense type matrix.
"""
from fractions import Fraction as F
from collections import defaultdict,Counter
from signed_hankel_native import mm,tr,spd
from rational_positional_shift import mv,dot,inverse
from single_operator_metric import I
from attention_all_use_embedding import addv,subv,scale,inverse_metric

def split_data(docs):
 """events (query_type,key_type,observed_value,base_target_probability)."""
 D=[]
 for doc in docs:
  C=Counter();R=[]
  for t,(q,k,y,b) in enumerate(doc):
   b=F(b)
   if not 0<b<=1:raise ValueError('base probability')
   R.append((q,k,y,b,F(C[y],t)if t else F(0),t));C[y]+=1
  D.append(tuple(R))
 return tuple(D)
class Birth:
 def __init__(self,U,G,beta,docs):
  self.U=tuple(tuple(map(F,r))for r in U);self.G=tuple(tuple(map(F,r))for r in G)
  self.d=len(G);self.beta=F(beta);self.D=split_data(docs)
  if self.beta<=0 or not spd(self.G)or mm(mm(tr(self.U),self.G),self.U)!=self.G:raise ValueError('metric')
  self.V=inverse_metric(self.U,self.G);self.zero=(F(0),)*self.d
 def forward(self,K):
  d=self.d;z=self.zero;R=defaultdict(lambda:z)
  for doc in self.D:
   P=N=I(d);S=defaultdict(lambda:z);T=z
   for q,k,y,b,a,t in doc:
    if t:
     v=mv(self.G,mv(P,subv(S[y],scale(T,a))))
     R[q]=addv(R[q],scale(v,1/(b*self.beta*t)))
    v=mv(N,K.get(k,z));S[y]=addv(S[y],v);T=addv(T,v)
    N=mm(self.V,N)
    if t:P=mm(self.U,P)
  return dict(R)
 def adjoint(self,Q):
  d=self.d;z=self.zero;R=defaultdict(lambda:z);U=tr(self.U);V=tr(self.V)
  for doc in self.D:
   P=N=I(d);S=defaultdict(lambda:z);T=z
   for j,(q,k,y,b,a,t) in enumerate(reversed(doc)):
    if j:R[k]=addv(R[k],mv(P,subv(S[y],T)))
    if t:
     v=mv(N,scale(mv(self.G,Q.get(q,z)),1/(b*self.beta*t)))
     S[y]=addv(S[y],v);T=addv(T,scale(v,a))
    N=mm(V,N)
    if j:P=mm(U,P)
  return dict(R)
 def bilinear(self,Q,K):
  C=self.forward(K);return sum(dot(Q.get(q,self.zero),v)for q,v in C.items())
def direct(B,Q,K):
 out=F(0);z=B.zero
 for doc in B.D:
  for q,k,y,b,a,t in doc:
   if not t:continue
   for s,(_,k0,y0,*_)in enumerate(doc[:t]):
    v=K.get(k0,z)
    for _ in range(t-1-s):v=mv(B.U,v)
    out+=dot(Q.get(q,z),mv(B.G,v))*(int(y0==y)-a)/(b*B.beta*t)
 return out
def sign_proposal(B,seed,Q2,K2):
 """One data-derived proposal from exact C/C* products; no optimal singular
 vector claim. Sign coordinates use maximum safe dyadic scale, no threshold.
 """
 from adaptive_signed_precision import ceil_log2
 from rational_positional_shift import metric
 def project(x,cap):
  v=tuple(F((a>0)-(a<0))for a in x);n=metric(B.G,v,v)
  if not n:return v
  if F(cap)<=0:raise ValueError('norm cap')
  p=max(0,(ceil_log2(n/F(cap))+1)//2)
  return scale(v,F(1,1<<p))
 K={k:project(v,K2)for k,v in seed.items()};Q={q:project(v,Q2)for q,v in B.forward(K).items()}
 K={k:project(v,K2)for k,v in B.adjoint(Q).items()}
 return Q,K,B.bilinear(Q,K)

def control():
 from random import Random
 r=Random(8);U=((F(3,5),F(-4,5)),(F(4,5),F(3,5)));G=I(2);N=0
 for _ in range(25):
  D=[[(r.randrange(4),r.randrange(5),r.randrange(3),F(r.randrange(1,7),7))for j in range(r.randrange(1,12))]for i in range(r.randrange(1,5))]
  B=Birth(U,G,2,D);Q={i:tuple(F(r.randrange(-4,5),7)for j in range(2))for i in range(4)};K={i:tuple(F(r.randrange(-4,5),7)for j in range(2))for i in range(5)}
  a=B.bilinear(Q,K);b=sum(dot(K.get(k,B.zero),v)for k,v in B.adjoint(Q).items());assert a==b==direct(B,Q,K);N+=1
 return dict(controls=N,scope='exact analytic neutral derivative, not raw fitness')
if __name__=='__main__':print(control())

def kernel_upper_ratios(docs,beta,Q2,K2):
 """Every admitted kernel row has target attention bound by assigning
 maximum mass to matched values and minimum mass to all others.
 """
 beta=F(beta);r2=F(Q2)*F(K2)
 if F(Q2)<0 or F(K2)<0 or beta<=0 or beta*beta<=r2:raise ValueError('strict margin')
 # Rational upper rho<beta of sqrt(r2), from the actual margin.
 lo=F(0);hi=beta
 while hi==beta:
  x=(lo+hi)/2
  if x*x>=r2:hi=x
  else:lo=x
 if r2==0:hi=F(0)
 D=split_data(docs);R=[]
 for doc in D:
  for q,k,y,b,a,t in doc:
   if not t:R.append(F(1));continue
   c=a*t;up=(beta+hi)*c/((beta+hi)*c+(beta-hi)*(t-c))
   R.append(up/b)
 return R,hi

def prune_birth(docs,beta,Q2,K2,minimum_embedding_bytes,gate_cap=None,seconds=None):
 from dyadic_gate_optimizer import optimize
 R,rho=kernel_upper_ratios(docs,beta,Q2,K2)
 best,s=optimize(R,embedding_bytes=minimum_embedding_bytes,max_gate_bytes=gate_cap,seconds=seconds)
 return dict(pruned=s['status']=='optimal' and not best[1],upper=s['upper'],rho=rho,details=s)
