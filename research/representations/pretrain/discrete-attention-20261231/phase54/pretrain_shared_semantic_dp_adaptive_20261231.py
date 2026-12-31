from shared_dp_core import *
from time import perf_counter
import json,resource
from math import log2
class Adaptive:
 """Exact representation selection with caller's actual logical class/
 state budgets. Choose only by feasibility and robust easy geometry;
 never claim minimum full wall time. On failed trial restore old law and
 try exact alternative, pay its observed work; if none fit refuse."""
 def __init__(self,H,alpha,class_cap=None,state_cap=None):
  self.H=H;self.a=F(alpha);self.class_cap=class_cap;self.state_cap=state_cap;self.B=Counts(H,alpha,(),class_cap);self.P={self.B.zero:O};self.seen=set();self.log=[] 
 def update(self,X,*,force=None):
  J=tuple(sorted(self.seen|X.coords()));old=self.B;P=self.P;H=self.H
  plans=[];meta={}
  # Admissible class cap/refinement preflight; rejected records aren't
  # materialized after capacity denial (FiniteBase prior projection scan
  # still charged).
  if isinstance(old,Counts):
   cp,L=refine_plan(old,J,P,self.class_cap,self.state_cap);meta["count_plan"]=L
   if cp is not None:
    if tuple(J)==old.J:plans.append(("count",lambda:(old,P,{})))
    else:plans.append(("count",lambda:refine(old,P,J,self.class_cap,self.state_cap,cp)))
   n=count_cluster_plan(old,P,self.state_cap);meta["cluster_conversion_records"]=n
   if n is not None:plans.append(("cluster",lambda:count_to_cluster(old,P,self.state_cap)))
  else:
   plans.append(("cluster",lambda:(old,P,{})))
   cp,L=cluster_count_plan(old,P,J,self.class_cap,self.state_cap);meta["count_plan"]=L
   if cp is not None:plans.append(("count",lambda:cluster_to_count(old,P,J,self.class_cap,self.state_cap,cp)))
  # Robust simple preference: if every active hard observation names
  # exactly one currently projected class, count update has one branch
  # per state, whereas cluster reveal can branch. Otherwise maintain
  # incumbent representation when feasible. No timing prediction.
  one=False
  if cp is not None:
   new=cp[0];one=True
   for E in X.rows:
    for v,c,S in E:
     if S is not None and S and c:
      if sum(join(T,S)is not None for T in new.classes)!=1:one=False;break
    if not one:break
  want=force or ("count"if one else ("count" if isinstance(old,Counts) else "cluster"));plans.sort(key=lambda x:x[0]!=want)
  meta["preferred"]=want;meta["single_class_constraints"]=one;meta["tried"]=[]
  for name,f in plans:
   if force and name!=force:continue
   start=perf_counter()
   try:
    b,z,C=f();R,iv,L=forward(X,z,b,self.state_cap);assert iv[0]==iv[1]
   except Refuse as e:
    meta["tried"].append(dict(backend=name,refused=str(e),seconds=perf_counter()-start));continue
   self.P=R;self.B=b;self.seen=set(J);meta["tried"].append(dict(backend=name,seconds=perf_counter()-start,conversion=C,forward=L,backend_log=dict(b.log),states=len(R)));self.log.append(meta);return iv[0]
  self.log.append(meta);raise Refuse("no exact backend admitted")
def regret(alpha,H,counts):
 # Actual exact ratio comparing best iid categorical on observed latent
 # semantic program IDs vs collapsed DP prior. Supports arbitrary rational
 # α,H. This is a code/evidence ratio, not physical posterior size.
 a=F(alpha);n=sum(counts.values())
 if n==0:return O
 p=prod((rising(a*H[f],c)for f,c in counts.items()),start=O)/rising(a,n)
 q=prod((F(c,n)**c for c in counts.values()),start=O)
 return q/p
def reuse_bound(h,N,alpha=1):
 if N<0 or not 0<h<=1 or alpha<=0:raise ValueError
 if not N:return O
 # Uniform over all paths with ≤N informative draws of fixed f since
 # these sequential all-f masses are nonincreasing in n.
 return F(alpha)*h*factorial(N-1)/rising(F(alpha),N)
