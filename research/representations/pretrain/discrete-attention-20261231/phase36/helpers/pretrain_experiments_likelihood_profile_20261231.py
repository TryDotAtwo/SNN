"""Certified likelihood profile of a finite shared-operation family.
Positive affine observed-target law (fixed normalizers), actual VM1 private
wire cap. The continuous mixture is a relaxation, NEVER emitted as a model.
Exact or outward dyadic linear oracle, rational AM-GM bound, certified short
step. No dependence on heldout, raw candidate-output labels only scoring.
"""
from fractions import Fraction as F
from collections import Counter,defaultdict
from dataclasses import dataclass
import math,time
from pretrain_architecture_value_map_20261231 import fit_mapping,MapCodec

def factors(C,x,e=1):
 x=F(x);assert x>0
 C[x.numerator]+=e;C[x.denominator]-=e

def direct_sign(C):
 a=1;b=1
 for x,e in C.items():
  if e>0:a*=x**e
  elif e<0:b*=x**-e
 return (a>b)-(a<b)

def floorq(x,scale):
 x=F(x);return (x.numerator*scale)//x.denominator
def ceilq(x,scale):
 return -floorq(-x,scale)

@dataclass(frozen=True)
class Row:
 reference:F
 bias:F
 target:bytes
 coeff:dict
 weight:int=1
 def __post_init__(self):
  assert 0<self.reference<=1 and 0<self.bias<=1 and isinstance(self.weight,int) and self.weight>0
  assert isinstance(self.target,bytes) and all(isinstance(v,bytes)and a>=0 for v,a in self.coeff.items())
  assert self.bias+sum(self.coeff.values(),F(0))<=1

class Profile:
 def __init__(self,rows,cap,cmp=direct_sign):
  self.rows=tuple(rows);self.cap=cap;self.cmp=cmp;assert self.rows and isinstance(cap,int) and cap>=0
  self.N=sum(r.weight for r in self.rows)
  self.cells=sum(len(r.coeff) for r in self.rows)
  self.oracle_calls=0
 def vector(self,mapping):
  assert len(MapCodec.pack(mapping))<=self.cap
  return tuple(r.bias+sum((a for v,a in r.coeff.items()if mapping.get(v,v)==r.target),F(0))for r in self.rows)
 def signs(self,p,q=None,extra=F(1),n=0):
  # Product of p / q (reference if absent), with exact positive extra^n.
  if q is None:q=tuple(r.reference for r in self.rows)
  assert len(p)==len(q)==len(self.rows)
  C=Counter()
  for a,b,r in zip(p,q,self.rows):
   factors(C,F(a)/b,r.weight)
  if n:factors(C,extra,n)
  return self.cmp(C)
 def oracle_ideal(self):
  # Omniscient independent targets per row, ignores shared map/code.
  q=tuple(r.bias+sum(r.coeff.values(),F(0))for r in self.rows)
  return self.signs(q),q
 def scale(self,p):
  # Largest common power-of-two scale for a signed64 ledger using rounded
  # coarse integer upper on sum of all positive source and bias coefficients.
  # Arbitrarily large host integers are the general fallback, not wrapped.
  # This is solely precision/resource planning; all arithmetic below exact.
  H=sum(ceilq(F(r.weight)*(r.bias+sum(r.coeff.values(),F(0)))/a,1)for a,r in zip(p,self.rows))
  E=self.cells+len(self.rows)
  B=((1<<63)-1-E)//max(1,H)
  return 1<<max(0,B.bit_length()-1) if B>0 else 1
 def oracle(self,p,*,scale=None,exact=False):
  assert len(p)==len(self.rows) and all(a>0 for a in p)
  st=time.perf_counter();self.oracle_calls+=1
  if not exact and scale is None:scale=self.scale(p)
  if not exact:assert isinstance(scale,int) and scale>=1
  V=defaultdict(lambda:defaultdict(F if exact else int));base=F(0)if exact else 0
  for r,h in zip(self.rows,p):
   t=F(r.weight)/h;b=t*r.bias
   base+=b if exact else ceilq(b,scale)
   for v,a in r.coeff.items():
    if a:
     z=t*a
     V[v]['stop',r.target]+=z if exact else ceilq(z,scale)
  Q=fit_mapping(V,self.cap)
  U=base+Q['objective'] # true max ratio ≤ U (or equality exact).
  U=F(U) if exact else F(U,scale)
  q=self.vector(Q['mapping'])
  # Certified incumbent-to-axis derivative lower and exact tie/gain if needed.
  if exact:
   d=sum((F(r.weight)*(b/a-1) for r,a,b in zip(self.rows,p,q)),F(0))
   assert U==self.N+d
  else:d=F(sum(floorq(F(r.weight)*(b/a-1),scale)for r,a,b in zip(self.rows,p,q)),scale)
  assert U>=self.N+d
  # The continuous convex-hull optimum also lies under positive AM-GM upper.
  # A rounded U may be above the true optimum, never below.
  U=max(F(self.N),U)
  return dict(mapping=Q['mapping'],q=q,upper=U,derivative_lower=d,scale=None if exact else scale,wire=Q['wire'],oracle_stats=Q['stats'],wall=time.perf_counter()-st)
 def bound(self,p,U):
  """Sign of exact rational upper likelihood / reference likelihood."""
  assert U>=self.N
  return self.signs(p,extra=F(U)/self.N,n=self.N)
 def short_step(self,p,q,g):
  if g<=0:return None
  # log likelihood curvature -f''(x) ≤ Σw d_i²/min(p_i,q_i)².
  # Ceiling each positive term avoids huge common denominators, still safe.
  C=sum(ceilq(F(r.weight)*(b-a)**2/min(a,b)**2,1)for r,a,b in zip(self.rows,p,q))
  assert C>0
  u=min(F(1),g/C);assert u>0
  # Largest dyadic power ≤ u, exact and finite.
  j=max(0,u.denominator.bit_length()-u.numerator.bit_length())
  while F(1,1<<j)>u:j+=1
  while j and F(1,1<<(j-1))<=u:j-=1
  a=F(1,1<<j);pnew=tuple((1-a)*x+a*y for x,y in zip(p,q))
  assert self.signs(pnew,p)>0
  return pnew,a,F(a)*g/2
 def solve(self,*,max_oracles,deadline=None,exact=False,initial=None):
  """All returned no-go signs exact; budget exhaustion explicitly unresolved.
  max_oracles is caller resource allowance, not data tuning. The returned
  feasible map satisfies NLL alone; decision, full code and cost still external.
  """
  assert isinstance(max_oracles,int)and max_oracles>=0
  start=time.perf_counter();m={}if initial is None else dict(initial);p=self.vector(m)
  if self.signs(p)>=0:return dict(status='feasible deterministic map',mapping=m,wire=len(MapCodec.pack(m)),rounds=[],wall=time.perf_counter()-start)
  sign,_=self.oracle_ideal()
  if sign<0:return dict(status='certified infeasible, pointwise ideal',rounds=[],wall=time.perf_counter()-start)
  history=[];scale=None
  for k in range(max_oracles):
   if deadline is not None and time.perf_counter()>=deadline:break
   r=self.oracle(p,scale=scale,exact=exact);q=r.pop('q');qsign=self.signs(q)
   usign=self.bound(p,r['upper'])
   h={k:v for k,v in r.items()if k!='mapping'};h.update(q_sign=qsign,upper_sign=usign,anchor_sign=self.signs(p));history.append(h)
   if usign<0:return dict(status='certified infeasible, hull',rounds=history,wall=time.perf_counter()-start)
   if qsign>=0:return dict(status='feasible deterministic map',mapping=r['mapping'],wire=r['wire'],rounds=history,wall=time.perf_counter()-start)
   if h['anchor_sign']>=0:return dict(status='feasible relaxation only',rounds=history,wall=time.perf_counter()-start)
   step=self.short_step(p,q,r['derivative_lower'])
   if step is None:
    if exact:return dict(status='no strict descent from hull optimum; unresolved sign',rounds=history,wall=time.perf_counter()-start)
    # A near-tie may be rounding, not stationarity. Refine only if budget.
    scale=2*r['scale'];history[-1]['action']='refine'
   else:
    p,a,g=step;history[-1]['step']=a;history[-1]['certified_log_gain_lower']=g;scale=None
  return dict(status='budget unresolved',rounds=history,wall=time.perf_counter()-start)

def selftest():
 import itertools,random
 R=random.Random(20261231);checks=Counter()
 # Whole maps enumerate identity or one of two observed target outputs;
 # any other output has nonnegative target reward no greater than identity.
 # A finite test of exact linear bound and conditional hull feasibility.
 V=(b'a',b'ab',b'b');Y=(b'x',b'y')
 for trial in range(20):
  rows=[]
  for i in range(4):
   d={v:F(R.randrange(0,5),32)for v in V}
   rows.append(Row(F(R.randrange(3,17),32),F(1,8),Y[i%2],d,R.randrange(1,4)))
  cap=R.randrange(0,21);P=Profile(rows,cap)
  ops=[]
  for v in itertools.product(*[(x,*Y)for x in V]):
   m={a:b for a,b in zip(V,v)if a!=b}
   if len(MapCodec.pack(m))<=cap:ops.append((m,P.vector(m)))
  assert ops
  weights=[R.randrange(1,5)for _ in ops];z=sum(weights)
  p=tuple(sum((w*q[i]for (_,q),w in zip(ops,weights)),F(0))/z for i in range(len(rows)))
  exact=P.oracle(p,exact=True);rnd=P.oracle(p,scale=1<<6)
  maxratio=max(sum((F(r.weight)*a/b for r,a,b in zip(rows,q,p)),F(0))for _,q in ops)
  assert exact['upper']==maxratio<=rnd['upper'];checks['linear_oracle']+=1
  # Compare actual every legal deterministic vector and mixture to the same
  # exact product bound, never numeric logs or sample-only "guarantee".
  for m,q in ops:
   assert P.signs(q,p,extra=F(P.N)/exact['upper'],n=P.N)<=0
   assert P.signs(q,p,extra=F(P.N)/rnd['upper'],n=P.N)<=0
   checks['all_legal_maps']+=2
  if exact['derivative_lower']>0:
   pn,a,g=P.short_step(p,exact['q'],exact['derivative_lower']);assert P.signs(pn,p)>0
   checks['certified_short_steps']+=1
  for k in (0,1,3):
   q=P.solve(max_oracles=k,exact=(k==3));s=q['status']
   if s.startswith('certified infeasible'):assert all(P.signs(x)<0 for _,x in ops)
   if s=='feasible deterministic map':assert P.signs(P.vector(q['mapping']))>=0
   checks['solver_status']+=1
 # Strictly better relaxed mixture can be feasible even when no legal map is.
 P=Profile((Row(F(3,8),F(1,8),b'x',{b'a':F(3,4)}),Row(F(3,8),F(1,8),b'y',{b'a':F(3,4)})),8)
 qa=P.vector({b'a':b'x'});qb=P.vector({b'a':b'y'});p=tuple((a+b)/2 for a,b in zip(qa,qb))
 assert P.signs(qa)<0 and P.signs(qb)<0 and P.signs(p)>0 and P.oracle(p,exact=True)['upper']==P.N
 checks['relaxation_not_checkpoint']+=1
 return dict(checks)
if __name__=='__main__':print(selftest())
