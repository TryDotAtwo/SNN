"""Proper prequery latent interval joint likelihood: target projection.
Actual old QFC copy donor interpolated with before/after selected
latent endpoint region; source causal route from preceding observed
fragment. Full source H/L_old, outer joint gate (before query) proper.
All numeric theta choices are proposals, exact target source score and
all-rate outer concavity at each theta. Full query marginal later.
"""
from pathlib import Path
from fractions import Fraction as F
from bisect import bisect_left
from collections import defaultdict,Counter
from directed_source_score import fit_rate,score
from recovered_source_base import u
from causal_native_package import blob
from scipy.optimize import minimize_scalar
import numpy as np,pickle,json,time,sys,math,resource
def deltas(r,s,e,lam):
 P=r['positions'];N=len(P);out=[]
 for key,Q,ids in r['events']:
  D=F(len(ids),N);values=[F(0)]
  for x in (s,e):
   n=bisect_left(P,x);h=bisect_left(ids,n)
   before=F(h,n)if n else D;after=F(len(ids)-h,N-n)if n<N else D
   values.extend((lam*(before-D)/Q,lam*(after-D)/Q))
  assert all(1+x>0 for x in values);out.append((key,tuple(values)))
 return tuple(out)
def wire(default,rows,theta,gamma):
 out=b'RPQ1'+u(default)+u(len(rows))
 for key,role in sorted(rows.items(),key=lambda x:(x[0]is not None,x[0]or b'')):
  out+=bytes([key is not None])+(blob(key)if key is not None else b'')+u(role)
 return out+u(theta.numerator)+u(theta.denominator)+u(gamma.numerator)+u(gamma.denominator)
def main(sec):
 t=time.monotonic();P=pickle.loads(Path('phase475_prequery_interval_packet.private.bin').read_bytes())
 from causal_native_package import Reader
 r=Reader(Path('phase449_fragment_query_origin.cp.private.bin').read_bytes());assert r.raw(4)==b'QFC1';lam=F(r.uint(),r.uint())
 rows=[];I=[];W=[];T=max(len(r['events'])for r in P);D=1<<24
 for i,r in enumerate(P):
  B0,B1=r['direct'];H=[]
  for s,e,l,h in r['hits']:
   p=deltas(r,s,e,lam);H.append((l/B1,h/B0,p));I.append(i);W.append(float((l/B1+h/B0)/2))
  rows.append(H)
 I=np.asarray(I,dtype=int);W=np.asarray(W);N=len(P)
 # Complete native global roles (neutral, start/end × prefix/suffix).
 # Optional actual data-derived causal route candidates, no hand masks.
 candidates=[('global_'+str(role),role,{})for role in range(5)]
 q=Path('phase478_route_candidates.private.bin')
 if q.exists():
  candidates.extend(pickle.loads(q.read_bytes()))
 results=[];best=None
 for name,default,routes in candidates:
  if time.monotonic()-t>sec:break
  C=np.zeros((len(I),T));z=0
  for fr in rows:
   for l,h,p in fr:
    for j,(key,ds)in enumerate(p):C[z,j]=float(ds[routes.get(key,default)])
    z+=1
  assert z==len(I)
  def ratio(th):
   q=np.prod(1+th*C,axis=1)*W
   return np.bincount(I,weights=q,minlength=N)
  def numeric(th):
   R=ratio(th);D0=R-1
   if D0.sum()<=0:return 0.,0.
   lo,hi=0.,1.
   # Physical source count determines only proposal precision.
   for _ in range(N.bit_length()+1):
    x=(lo+hi)/2
    if np.sum(D0/(1+x*D0))>0:lo=x
    else:hi=x
   g=(lo+hi)/2
   if min(R)>0 and np.sum(D0/R)>=0:g=1.
   return float(np.log2(1+g*D0).sum()),g
  if default or routes:
   m=minimize_scalar(lambda x:-numeric(x)[0],bounds=(0,1),method='bounded',options={'xatol':1/N})
   ths={F(0),F(1),F(float(m.x)).limit_denominator(N)}
  else:ths={F(0)}
  out=[]
  for th in sorted(ths):
   R=[]
   for fr in rows:
    l=h=F(0)
    for a,b,p in fr:
     z=F(1)
     for key,ds in p:z*=1+th*ds[routes.get(key,default)]
     l+=a*z;h+=b*z
    R.append((l,h))
   # Every actual raw reference in context has positive prior hit mass.
   assert all(0<x<=y for x,y in R)
   Q=fit_rate(R,24);U=min(x[3]for x in Q);Q.append((F(1),*score(R,F(1),24),0))
   best0=dict(theta=[th.numerator,th.denominator],gamma=[0,1],raw=[0.,0.],paid=[0.,0.],fee_bits=0)
   for g,l,h,_ in Q:
    cp=wire(default,routes,th,g);fee=8*len(blob(cp))
    if l/D-fee>best0['paid'][0]:
     best0=dict(theta=[th.numerator,th.denominator],gamma=[g.numerator,g.denominator],raw=[l/D,h/D],paid=[l/D-fee,h/D-fee],fee_bits=fee)
     Path('phase478_'+name+'.cp.private.bin').write_bytes(cp)
   lowfee=8*len(blob(wire(default,routes,th,F(1))))
   out.append(dict(best=best0,all_outer_rate_raw_upper=U/D,all_outer_paid_upper=max(0.,U/D-lowfee)))
   if best is None or best0['paid'][0]>best[0]:
    best=(best0['paid'][0],name,default,routes,th,F(*best0['gamma']))
  results.append(dict(name=name,default=default,private_route_rows=len(routes),offers=out))
  print(json.dumps(results[-1]),flush=True)
 O=dict(scope='actual complete TRAIN target-projection joint query+answer likelihood under proper prequery interval prior, finite adaptive theta points and exact all outer rates at each, actual physical route+gates code; not full query-marginal or detached control yet, no heldout',frames=N,context_hits=len(I),candidates=results,best_candidate=None if best is None else best[1],best_paid=None if best is None else best[0],seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 if best and best[0]>0:Path('phase478_best_route.private.bin').write_bytes(pickle.dumps(best[1:]))
 Path('phase478_joint_query_target_fit.json').write_text(json.dumps(O,indent=2));print(json.dumps(O))
if __name__=='__main__':main(float(sys.argv[1]))
