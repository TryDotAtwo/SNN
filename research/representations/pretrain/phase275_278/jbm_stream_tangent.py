"""Exact directed all-static tangent for one nonlinear binary simplex
and jointly-affine remaining complete rows. Streams actual positive
frame factors, no duplicate compiled full coefficient tape. Generic
unsupported scopes refuse, owner fallback remains available.
"""
from math import comb
from fractions import Fraction as F
from predictive_state_operations import ticks
from joint_latent_parse import Refused
from bayesian_marked_forest import guard,Refused as BayesRefused

def ceil(q):return -((-q.numerator)//q.denominator)
def geometry(priors,frames,L):
 ar=tuple(len(a)for k,a in priors);degree=[0]*len(ar);active=set()
 for f in frames:
  for e,v in f.joint.terms:
   L.charge(1+len(e));D=dict(e)
   for r,c in D.items():
    if not 0<=r<len(ar)or len(c)!=ar[r]or any(type(x)is not int or x<0 for x in c):raise ValueError('actual complete exponent geometry')
    z=sum(c);degree[r]=max(degree[r],z)
    if z:active.add(r)
 N=tuple(r for r in active if degree[r]>1);H=tuple(sorted(active-set(N)))
 if len(N)>1 or N and ar[N[0]]!=2:raise Refused('actual nonlinear rows require general simplex bound')
 for f in frames:
  for e,v in f.joint.terms:
   if sum(sum(c)for r,c in e if r in H)>1:raise Refused('actual non-joint-affine row support')
 return ar,tuple(degree),N,H

def value(f,x,L):
 a=b=F(0)
 for e,p in f.joint.terms:
  v=F(1)
  for r,c in e:
   for y,n in zip(x[r],c):
    if n:v*=y**n
  L.charge(1+len(e));a+=p[0]*v;b+=p[1]*v;guard(L,a,b)
 if not 0<a<=b:raise ArithmeticError('actual positive old reserve')
 return a,b

def one_cut(priors,frames,L,bits,geo,x):
 ar,deg,N,H=geo;S=1<<bits;D=deg[N[0]]if N else 0;r0=N[0]if N else None;slots=((None,None),)+tuple((r,i)for r in H for i in range(ar[r]));I={k:i for i,k in enumerate(slots)};count=len(frames);hi=lo=0
 L.take((D+1)*len(slots))
 try:
  Q=[[0]*len(slots)for k in range(D+1)]
  for f in frames:
   a,b=value(f,x,L);c=(a+b)/2;lo+=ticks(a,bits)[0];hi+=ticks(c,bits)[1]
   for e,p in f.joint.terms:
    E=dict(e);A,B=E.get(r0,(0,0))if r0 is not None else (0,0);d=A+B
    t=[(r,j)for r in H for j,n in enumerate(E.get(r,()))if n]
    if len(t)>1:raise ArithmeticError('actual jointly affine monomial')
    j=I[t[0]if t else (None,None)];w=p[1]/c
    for k in range(A,A+D-d+1):
     L.charge();q=F(S*comb(D-d,k-A),comb(D,k))*w;Q[k][j]+=ceil(q);L.charge(0)
  C=[]
  for k,R in enumerate(Q):
   z=R[0];ix=[]
   for r in H:
    j=max(range(ar[r]),key=lambda j:R[I[r,j]]);z+=R[I[r,j]];ix.append(j)
   C.append((z,k,tuple(ix)))
  z,k,ix=max(C);d=z-count*S
  # If d<0, log2(e)>1 means d is already an upper.
  U=hi+(ceil(F(3*d,2))if d>=0 else d)
  p=[tuple(v)for v in x]
  if r0 is not None:p[r0]=(F(k,D),F(D-k,D))if D else p[r0]
  for r,j in zip(H,ix):p[r]=tuple(F(int(i==j))for i in range(ar[r]))
  return U,lo,tuple(p)
 finally:L.release((D+1)*len(slots))

def bound(priors,frames,L,bits,fee,*,previous_upper=None):
 geo=geometry(priors,frames,L);x=tuple(tuple(a/sum(A)for a in A)for k,A in priors);U=previous_upper;best=None;seen=set();cuts=0;reason=None
 try:
  while x not in seen:
   seen.add(x);u,p,y=one_cut(priors,frames,L,bits,geo,x);cuts+=1;U=u if U is None else min(U,u);best=p if best is None else max(best,p)
   if best>U:raise ArithmeticError('actual static witness contradicts upper')
   if U<=fee or best>fee:break
   # Next anchor is a feasible point chosen by the exact current
   # aggregate tangent maximizer; no fixed resolution/step schedule.
   if y==x:break
   x=y
 except (Refused,BayesRefused,MemoryError)as ex:reason=str(ex)
 return dict(upper=U,paid_upper=None if U is None else U-fee,point_lower=best,point_paid_lower=None if best is None else best-fee,excluded=U is not None and U<=fee,static_point_open=best is not None and best>fee,cuts=cuts,degrees=geo[1],nonlinear=geo[2],affine=geo[3],refusal=reason,named=L.receipt())

def dynamic_terms(f,rate):
 """Owner-certified exact affine gate f=(1-rate)+rate*g.
 Remove only the known constant reserve, never target-dependent mass.
 """
 a=F(rate);seen=False
 for e,p in f.joint.terms:
  if not e:
   if seen or p[1]<1-a:raise ValueError('actual unique exact old reserve')
   seen=True;p=(max(F(0),p[0]-(1-a)),p[1]-(1-a))
  if p[1]:yield e,(p[0]/a,p[1]/a)
 if not seen:raise ValueError('actual constant positive base reserve')

def all_rate_cut(priors,frames,L,bits,geo,x,anchor_rate,tape_rate):
 ar,deg,N,H=geo;S=1<<bits;D=deg[N[0]]if N else 0;r0=N[0]if N else None;slots=((None,None),)+tuple((r,i)for r in H for i in range(ar[r]));I={k:i for i,k in enumerate(slots)};count=len(frames);hi=lo=A0=0
 L.take((D+1)*len(slots))
 try:
  Q=[[0]*len(slots)for k in range(D+1)]
  for f in frames:
   if anchor_rate:
    a=b=F(0)
    for e,p in dynamic_terms(f,tape_rate):
     v=F(1)
     for r,c in e:
      for y,n in zip(x[r],c):
       if n:v*=y**n
     L.charge(1+len(e));a+=p[0]*v;b+=p[1]*v;guard(L,a,b)
    a=1-anchor_rate+anchor_rate*a;b=1-anchor_rate+anchor_rate*b
   else:a=b=F(1)
   if not 0<a<=b:raise ArithmeticError('actual positive reference anchor')
   c=(a+b)/2;lo+=ticks(a,bits)[0];hi+=ticks(c,bits)[1];A0+=ceil(F(S)/c)
   for e,p in dynamic_terms(f,tape_rate):
    E=dict(e);A,B=E.get(r0,(0,0))if r0 is not None else (0,0);d=A+B;t=[(r,j)for r in H for j,n in enumerate(E.get(r,()))if n]
    if len(t)>1:raise ArithmeticError('actual jointly affine dynamic monomial')
    j=I[t[0]if t else (None,None)];w=p[1]/c
    for k in range(A,A+D-d+1):
     L.charge();Q[k][j]+=ceil(F(S*comb(D-d,k-A),comb(D,k))*w)
  C=[]
  for k,R in enumerate(Q):
   z=R[0];ix=[]
   for r in H:
    j=max(range(ar[r]),key=lambda j:R[I[r,j]]);z+=R[I[r,j]];ix.append(j)
   C.append((z,k,tuple(ix)))
  z,k,ix=max(C);d=max(A0,z)-count*S;U=hi+(ceil(F(3*d,2))if d>=0 else d)
  p=[tuple(v)for v in x]
  if r0 is not None and D:p[r0]=(F(k,D),F(D-k,D))
  for r,j in zip(H,ix):p[r]=tuple(F(int(i==j))for i in range(ar[r]))
  return U,lo,tuple(p),F(0)if A0>=z else F(1,2),z-A0
 finally:L.release((D+1)*len(slots))

def bound_all_rates(priors,frames,L,bits,minimum_active_fee,*,tape_rate,owner_certified=False):
 if not owner_certified or not 0<F(tape_rate)<1 or type(minimum_active_fee)is not int or minimum_active_fee<0:raise ValueError('actual certified affine gate and minimum active CP fee')
 geo=geometry(priors,frames,L);x=tuple(tuple(a/sum(A)for a in A)for k,A in priors);rate=F(0);U=best=None;seen=set();cuts=0;reason=None;derivative=None
 try:
  while (x,rate)not in seen:
   seen.add((x,rate));u,p,y,r,d=all_rate_cut(priors,frames,L,bits,geo,x,rate,F(tape_rate));cuts+=1;U=u if U is None else min(U,u);best=p if best is None else max(best,p)
   if cuts==1:derivative=d
   if best>U:raise ArithmeticError('actual static witness contradicts all-rate upper')
   if U<=minimum_active_fee or best>minimum_active_fee:break
   if (y,r)==(x,rate):break
   x,rate=y,r
 except (Refused,BayesRefused,MemoryError)as ex:reason=str(ex)
 return dict(upper=U,paid_upper=None if U is None else U-minimum_active_fee,point_lower=best,point_paid_lower=None if best is None else best-minimum_active_fee,excluded_active=U is not None and U<=minimum_active_fee,static_active_point_open=best is not None and best>minimum_active_fee,cuts=cuts,derivative_at_zero_upper_ticks=derivative,degrees=geo[1],nonlinear=geo[2],affine=geo[3],refusal=reason,named=L.receipt())
