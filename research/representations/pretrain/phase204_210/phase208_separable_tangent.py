"""One exact partial-posterior relaxation tangent after independent
per-response-class numerical optimization of the actual separable problem.
Numeric proposals only: exact rational feasibility and directed bound decide.
No raw acquisition.
"""
import json,time,resource,sys
from pathlib import Path
from fractions import Fraction as F
from collections import defaultdict
import numpy as np
from scipy.optimize import minimize
from phase194_joint_local import read_local
from partial_semantic_posterior_upper import Panel
from joint_latent_parse import Limits
t=time.perf_counter();rec=int(sys.argv[1]);sec=float(sys.argv[2]);cache=json.load(open('phase207_iso_panel.private.json'));p0=json.load(open('phase207_iso_partial_upper.json'));_,(_,_,_,_,B)=read_local(Path('phase194_local_joint_direct.private.bin').read_bytes());A=B.answers;bits=p0['bits'];S=1<<bits;L=Limits(sys.maxsize,rec,sec)
with Panel(A,bits,L)as H:
 sentinel=b''
 while sentinel in A:sentinel+=b'\0'
 for W,p,j,n in cache['frames']:
  H.add(tuple((('iso',i),F(*a))for i,a in W),A[j-1]if j>0 else sentinel,F(*p),n)
 assert all(len(f.weights)==1 for f in H.frames)
 D=defaultdict(list)
 for f in H.frames:
  i,a=f.weights[0];D[i].append((f,a))
 K=1+len(A);rows=[];numerical_ok=0
 for i in range(len(H.C)):
  V=D[i];r0=[];M=[];N=[]
  for f,a in V:
   r0.append(float((1-a)/f.old));q=[0.0]*K;q[0]=float(a)
   if f.target>=0:q[f.target]=float(a/f.old)
   M.append(q);N.append(f.count)
  r0=np.asarray(r0);M=np.asarray(M);N=np.asarray(N)
  if len(V)==1:
   x=np.zeros(K);x[np.argmax(M[0])]=1.
  else:
   def fun(x):
    y=r0+M@x
    if np.any(y<=0):return 1e100
    return -float(np.dot(N,np.log(y)))
   def jac(x):
    y=r0+M@x
    if np.any(y<=0):return np.zeros(K)
    return -(N/y)@M
   s=minimize(fun,np.ones(K)/K,jac=jac,method='SLSQP',bounds=[(0,1)]*K,constraints={'type':'eq','fun':lambda x:sum(x)-1,'jac':lambda x:np.ones(K)})
   x=np.maximum(0,s.x);numerical_ok+=bool(s.success)
  F0=tuple(F(float(v))for v in x);z=sum(F0);rows.append(tuple(v/z for v in F0)if z else (F(1),)+(F(0),)*(K-1))
 lo,hi,G,J=H.bound(tuple(rows));req=p0['required_raw_ticks'];out=dict(scope='actual single-known-class per-frame partial posterior all-rate convex relaxation; numeric proposals, exact directed tangent authority',complete_frames=H.N,classes=len(H.C),known_mass_mean=p0['known_mass_mean'],raw_upper_bits=min(p0['raw_upper_bits'],hi/S),relaxed_lower_bits=max(p0['relaxed_lower_bits'],lo/S),required_raw_bits=req/S,hard_excluded=hi<=req,relaxation_cannot_exclude=lo>req,numerical_multiclass_optimizer_success=numerical_ok,exact_tangent=True,seconds=time.perf_counter()-t,peak_named=L.peak,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
Path('phase208_separable_tangent.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
