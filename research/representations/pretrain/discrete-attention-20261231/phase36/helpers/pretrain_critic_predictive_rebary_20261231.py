"""Rank-bounded re-barycentric physical ticket state.
Depends only on exact canonical predictive hull reference.
No corpus. All-future dominance (not hidden componentwise trajectory).
"""
from fractions import Fraction as F
from itertools import product,permutations
from pretrain_critic_predictive_convex_hull import reduce,bary,forward,project,law,random_T,random_law
from random import Random

def mix(V,p):
 return tuple(sum(x*v[i] for x,v in zip(p,V)) for i in range(len(V[0])))

def sparsify(V,weights):
 """Exact canonical re-barycentrization of any normalized vertex mixture."""
 s=sum(weights);assert s>0
 v=tuple(x/s for x in mix(V,weights))
 a=bary(v,V);assert a is not None and sum(a)==1
 return a

def physical(V,Q,a,w,D,ret=False):
 """Store only nonzero vertex IDs and tickets; dense tuples below are
 reference arithmetic, not claimed physical layout.
 """
 d=len(V[0]);assert D>=d
 a=sparsify(V,a);z=project(a,D);Z=F(1)
 bound=F(D-sum(x>0 for x in z)+1,D);peak=sum(x>0 for x in z);peak_before=peak;checks=0
 # Initial projection only affects future raw data, charge for nonempty w.
 for t,y in enumerate(w):
  v=forward(Q,tuple(F(x,D) for x in z),y);s=sum(v);Z*=s
  if not s:return F(0),F(0),peak,peak_before,None,checks
  peak_before=max(peak_before,sum(x>0 for x in v));a=sparsify(V,v)
  z=project(a,D);k=sum(x>0 for x in z);peak=max(peak,k);assert k<=d
  lam=F(D-k+1,D)
  # Strong certificate in complete predictive function cone: since a
  # has exactly the same raw-word law as v/s and z/D >=lam*a.
  assert mix(V,a)==tuple(x/s for x in mix(V,v))
  assert all(F(x,D)>=lam*b for x,b in zip(z,a));checks+=1
  if t+1<len(w):bound*=lam
 return Z,bound,peak,peak_before,z,checks

def hex_model():
 # Construct invariant predictive hull using all six permutations of
 # (1/6,1/3,1/2). These are exactly vertices of {v_i∈[1/6,1/2],sum=1}.
 # Primitive process emits each of three symbols, diagonal preference.
 # After observation, hidden transition: 1/4 retention + 3/4 uniform reset.
 # Every normalized derivative in [1/4,1/2]^3∩simplex hence in hexagon.
 V=tuple(sorted(set(permutations((F(1,6),F(1,3),F(1,2))))))
 E=tuple(tuple(F(1,2) if i==y else F(1,4) for y in range(3)) for i in range(3))
 S=tuple(tuple(F(1,4)*int(i==j)+F(1,4) for j in range(3)) for i in range(3))
 Q=[]
 for v in V:
  row=[]
  for y in range(3):
   f=tuple(sum(v[i]*E[i][y]*S[i][j] for i in range(3)) for j in range(3))
   s=sum(f);a=bary((F(1),)+tuple(x/s for x in f),tuple((F(1),)+v for v in V));assert a is not None
   row.append(tuple(s*x for x in a))
  Q.append(tuple(row))
 Q=tuple(Q)
 # Initial full hull uniform. Conditional state after rounding may be
 # different; exact law unchanged under canonical reduction.
 return Q,(F(1,len(V)),)*len(V)

def main():
 R=Random(20261231);tests=0;projection_checks=0;peak=0;peak_before=0
 Q,p=hex_model();W,V,Q,a,M=reduce(Q,p)
 assert len(V)==6 and len(W)==3
 # Include all generated words up to length5, no cherry-picked trajectory.
 for t in range(1,6):
  for w in product(range(3),repeat=t):
   x,b,k,h,z,c=physical(V,Q,a,w,8)
   assert x>=b*law(Q,a,w)
   assert x>=F(8-len(W)+1,8)**t*law(Q,a,w)
   tests+=1;projection_checks+=c;peak=max(peak,k);peak_before=max(peak_before,h)
 hex=dict(rank=len(W),vertices=len(V),peak_tickets=peak,peak_direct_posterior_support=peak_before,paths=tests)
 for _ in range(18):
  n=R.randrange(1,5);T=random_T(R,n,2);p=random_law(R,n)
  W,V,Q,a,M=reduce(T,p);d=len(W);D=max(4,d)+R.randrange(1,4)
  for t in range(1,5):
   for w in product(range(2),repeat=t):
    q,b,k,h,z,c=physical(V,Q,a,w,D);ex=law(Q,a,w)
    assert q>=b*ex and q>=F(D-d+1,D)**t*ex and k<=d
    tests+=1;projection_checks+=c
 print(dict(hex=hex,whole_paths=tests,cone_projection_checks=projection_checks))
if __name__=="__main__":main()
