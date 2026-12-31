"""Proper positive-base reserve for arbitrary integer quadratic amplitudes.

lambda=r/s>0 is a declared or learned paid parameter. The base share is at
least lambda/(1+lambda); bounded-amplitude certificate can admit lambda=0.
All likelihood edits are exact, including changes to other output numerators.
"""
from fractions import Fraction as F
from collections import Counter,defaultdict
from causal_squared_features import base_counts,value
import math

def law(D,A,lam):
 if lam<0:raise ValueError('reserve')
 r,s=lam.numerator,lam.denominator;z=sum(a*a for a in A);d=sum(D)
 Z=d*(s+(r+s)*z)
 return tuple(F(c*(s+r*z)+s*d*a*a,Z)for c,a in zip(D,A))
def minimum_lambda(base_stop_min,expected_bound):
 # Sufficient uniform floor base_stop_min*lambda/(1+lambda)>=1/E.
 # If E*b<=1, no finite lambda satisfies this particular bound.
 b=F(base_stop_min);E=F(expected_bound)
 if E*b<=1:return None
 return 1/(E*b-1)
def bounded_amplitudes(model,max_prefix=None):
 M,q,W=model;B=[0]*q
 for (f,y),w in W.items():
  u,h,m=f
  if m!=0 or not u:v=1
  elif max_prefix is not None:v=math.comb(max_prefix,len(u))if len(u)<=max_prefix else 0
  else:return None
  B[y]+=abs(w)*v
 return sum(v*v for v in B)
def certify(model,lam,max_prefix=None,hard_horizon=False):
 if lam<0:raise ValueError('reserve')
 M,q,W=model;B0=min(F(C.get(0,0)+1,sum(C.values())+q)for C in [*M[1].values(),M[2]])
 if lam>0:floor=B0*lam/(1+lam);return dict(proper=True,stop_floor=str(floor),mean_upper=str(1/floor),method='positive base reserve')
 S=bounded_amplitudes(model,None)
 if S is None and max_prefix is not None:
  C=bounded_amplitudes(model,max_prefix)
  return dict(proper=True if hard_horizon else None,method='declared enforced hard horizon'if hard_horizon else'bounded prefix only; global properness unresolved',finite_prefix_stop_floor=str(B0/(1+C)),mean_upper=max_prefix if hard_horizon else None)
 if S is not None:
  floor=B0/(1+S);return dict(proper=True,stop_floor=str(floor),mean_upper=str(1/floor),method='bounded amplitudes')
 return dict(proper=None,method='unbounded amplitudes: separate proof required')
def delta(E,B,A,fvec,y,old,new,lam):
 r,s=lam.numerator,lam.denominator;D=new-old;X=defaultdict(int)
 for i,v in fvec:
  c=B[i];d=sum(c);z=sum(a*a for a in A[i]);a=A[i][y];b=a+D*v;z1=z-a*a+b*b
  oldZ=s+(r+s)*z;newZ=s+(r+s)*z1;n=sum(E[i][1].values())
  X[oldZ]+=n;X[newZ]-=n
  for k,m in E[i][1].items():
   ak=A[i][k];a1=b if k==y else ak
   oldN=c[k]*(s+r*z)+s*d*ak*ak;newN=c[k]*(s+r*z1)+s*d*a1*a1
   X[newN]+=m;X[oldN]-=m
 N=Q=1
 for a,k in X.items():
  if k>0:N*=a**k
  elif k<0:Q*=a**(-k)
 return F(N,Q)
def control():
 from itertools import product
 from random import Random
 rnd=Random(0);n=0
 for r,s in [(0,1),(1,8),(1,2),(1,1),(7,3)]:
  lam=F(r,s)
  for _ in range(50):
   q=4;E=[((),Counter({i:rnd.randrange(1,4)for i in range(q)}))for t in range(5)]
   B=[tuple(rnd.randrange(1,8)for i in range(q))for t in E]
   A=[[rnd.randrange(-4,5)for _ in range(q)]for t in E]
   y=rnd.randrange(q);w=rnd.choice((-1,0,1));z=rnd.choice((-1,0,1));V=[(i,rnd.randrange(1,5))for i in range(len(E))]
   P=F(1);Q=F(1)
   for i,v in V:
    old=law(B[i],A[i],lam);assert sum(old)==1
    Z=list(A[i]);Z[y]+=(z-w)*v;new=law(B[i],Z,lam);assert sum(new)==1
    for k,m in E[i][1].items():P*=old[k]**m;Q*=new[k]**m
   assert delta(E,B,A,V,y,w,z,lam)==Q/P;n+=1
 return dict(exact_edits=n,lambda_from_example=str(minimum_lambda(F(1,10),100)))
if __name__=='__main__':
 import json;print(json.dumps(control()))
