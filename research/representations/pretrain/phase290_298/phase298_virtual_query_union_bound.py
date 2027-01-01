"""Full shared global simplex upper over all actual virtual query donor laws.
No additional raw parsing or candidate subsets. Numerical Frank–Wolfe
only proposes a point; exact directed tangent is the authority.
"""
import pickle,json,time,sys,hashlib
from pathlib import Path
from fractions import Fraction as F
from math import ceil
import numpy as np
from predictive_state_operations import ticks,ln2_ticks
from phase233_causal_query_fit import ratio
from phase244_latent_key_geometry import load
from virtual_query_donors import Model
def run(sec):
 t=time.perf_counter();a,b,c,D,R,B=pickle.loads(Path('phase297_virtual_query_counts.private.bin').read_bytes())
 base,bank,G,*_=load();assert hashlib.sha256(base).hexdigest()==a and len(R)==len(B) and all(len(x)==len(D)for x in R);bits=24;Z=1<<bits;row=tuple((F(1),)+tuple(ratio(n,h,*p)[1]for n,h in x)for x,p in zip(R,B));u=sum(ticks(max(x),bits)[1]for x in row);N=len(row);fee=min(8*(len(Model(base,d,1,1).wire(G))-len(base))for d in D);H=np.array([[float(a)for a in x]for x in row]);p=np.zeros(H.shape[1]);p[0]=1;It=0
 # Iterate until actual dual gap < one serialized byte, or named time.
 while time.perf_counter()-t<sec:
  v=H@p;g=(H/v[:,None]).sum(0);j=int(np.argmax(g));gap=float(g[j]-N)
  if gap/np.log(2)<8:break
  q=H[:,j]-v;a=0.;b=1.
  while (b-a)*N>1:
   c=(a+b)/2
   if np.sum(q/(v+c*q))>0:a=c
   else:b=c
  x=(a+b)/2;p*=1-x;p[j]+=x;It+=1
 # Exact rational point, reserve old at least one ticket; rounding N
 # scale or first ULEB plateau chosen for bound, not accepted model.
 d=1+N;w=[int(ceil(d*x))for x in p];w[0]=max(1,w[0]);s=sum(w);grad=[0]*len(w);raw=0
 for x in row:
  v=sum((q*z for q,z in zip(w,x)if q),F(0))/s;raw+=ticks(v,bits)[1]
  for j,q in enumerate(x):grad[j]+=ceil(q/v*Z)
 # At any point gradient directional slope ≤ max(g)-N (exact);
 # ln2 directed positive lower; upper rounded outward.
 gap=max(0,max(grad)-N*Z);u2=raw+ceil(F(gap*Z,ln2_ticks(bits)[0]));out=dict(scope='all continuous common global simplex mixtures over actual 120 fixed source donor laws + strongest old, exact directed tangent; not data-dependent gate or unseen donor/provider nor alternative physical codec',frames=N,donors=len(D),frames_any_donor_can_improve=sum(max(x)>1 for x in row),raw_any_donor_per_frame_upper_bits=u/Z,min_actual_single_code_fee_bits=fee,paid_if_at_least_single_code_fee_bits=u/Z-fee,global_simplex_raw_upper_bits=min(u,u2)/Z,global_simplex_paid_if_min_fee_bits=min(u,u2)/Z-fee,numeric_steps=It,exact_tangent_gap_bits=(u2-raw)/Z,support=sum(x>0 for x in w),seconds=time.perf_counter()-t)
 return out
if __name__=='__main__':
 r=run(float(sys.argv[1]));Path('phase298_virtual_query_union_bound.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
