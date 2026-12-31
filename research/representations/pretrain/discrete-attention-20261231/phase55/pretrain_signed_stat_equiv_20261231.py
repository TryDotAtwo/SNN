"""Exact law equivalence of constant-mass-affine/reset SHN1 models
and code prior tests. Scope not arbitrary variable-mass affine state."""
from signed_stat_proposal import *
class Basis:
 def __init__(self):self.R={}
 def add(self,v):
  x=list(map(F,v))
  for j,r in sorted(self.R.items()):
   a=x[j]
   if a:x=[u-a*w for u,w in zip(x,r)]
  k=next((i for i,q in enumerate(x)if q),None)
  if k is None:return False
  a=x[k];self.R[k]=tuple(v/a for v in x);return True
def observable(B):
 d=len(B["init"]);A=[]
 for op,(w,c) in zip(B["ops"],B["readout"]):
  if op[0]=="reset":
   # y=(prefix probability,prefix probability*state), row-action.
   p=(w,)+c;z=(O,)+op[1];M=tuple(scale(z,a)for a in p)
  else:
   if any(c):raise Refuse("nonconstant affine mass: no linear realization here")
   M=((w,)+scale(op[2],w),)+tuple((Z,)+scale(x,w)for x in zip(*op[1]))
  A.append(M)
 return (O,)+B["init"],tuple(A),(O,)+(Z,)*d
def equal_law(B,C):
 if B["alphabet"]!=C["alphabet"]:raise Refuse("same declared alphabet required")
 a,A,w=observable(B);b,D,v=observable(C);M=Basis();Q=[(a,b,())];n=0
 while Q:
  x,y,h=Q.pop(0)
  if not M.add(x+y):continue
  n+=1
  if dot(x,w)!=dot(y,v):return False,h,n
  for k,z in enumerate(B["alphabet"]):Q.append((rm(x,A[k]),rm(y,D[k]),h+(z,)))
 return True,None,n
def code_prior_bound(length,reference_length,delta,N):
 """Return exact coefficients of high-conf Hellinger affinity bound
 if selected paid score >= the true coded reference. No assumed sample
 size/denominator. log2(1/delta) handled symbolically in report."""
 if min(length,reference_length)<0 or N<1 or not 0<F(delta)<1:raise ValueError
 # rho^N >= sqrt(pi(c)*pi(true)) * delta.
 # Squared form exact rational and no log.
 return F(delta)**2/F(1<<(length+reference_length))
def control():
 from pathlib import Path
 w=Path("signed_hankel_rotation_model.bin").read_bytes();B=read(w);R,q=gauge(B,eye(len(B["init"])),B["center"])
 e,h,n=equal_law(B,R);assert e and h is None
 A,ops,W=observable(B)
 for l in range(4):
  for x in product(B["alphabet"],repeat=l):
   p=A
   for z in x:p=rm(p,ops[B["alphabet"].index(z)])
   q0=O;u=B["init"]
   for z in x:
    i=B["alphabet"].index(z);q0*=raw_prob(B,u)[i];u=advance(B,u,i)
   assert dot(p,W)==q0
 # Distinct rational law arbitrarily close to a proper source by
 # shifting constant affine output mass and implicit STOP by epsilon.
 # No need know true denominator to generate rational alternatives.
 ep=F(1,1000003);P=list(B["readout"]);P[0]=(P[0][0]+ep,P[0][1]);P[-1]=(P[-1][0]-ep,P[-1][1]);C=read(wire(dict(alphabet=B["alphabet"],init=B["init"],ops=B["ops"],readout=tuple(P),G=B["G"])))
 assert certified(C)
 e,h,m=equal_law(B,C);assert not e and len(h)<=len(A)+len(observable(C)[0])-1
 a,b=tuple(dot(x,W)for x in (A,A));assert a==b==1
 # Proper code-gauge posterior relative odds retain actual prior mass
 # after any raw sample; same law is not parameter identification.
 return dict(equal_gauge=True,reachable_difference_basis=n,changed_witness=h,changed_basis=m,changed_wire_bytes=len(wire(C)),actual_prefix_linear_checks=sum(len(B["alphabet"])**i for i in range(4)),risk_squared_affinity_bound=str(code_prior_bound(8*len(w),8*len(w),F(1,20),1)))
