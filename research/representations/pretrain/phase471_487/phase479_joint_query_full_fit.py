"""Actual complete joint query+answer model and matched detached control.
Pre-query proper π (no observed-query pointer), identical proper old
QFC query/body+terminator reserve, causal endpoint region copy routing.
Exact query marginal by actual endpoint structure; full joint factor
and posterior-linked answer vs independent redraw. No heldout.
"""
from pathlib import Path
from fractions import Fraction as F
from bisect import bisect_left
from collections import defaultdict,Counter
from phase478_joint_query_target_fit import wire
from phase461_joint_boundary_panel import fl,ce
from directed_source_score import fit_rate,score,ticks
from causal_native_package import Reader,blob
import pickle,json,time,sys,resource
def factor_arrays(r,lam,default,routes,theta):
 P=r['positions'];N=len(P);A=[F(1)]*(N+1);B=A.copy();roles=set()
 for key,Q,ids in r['events']:
  role=routes.get(key,default)
  if not role:continue
  roles.add(role);D=F(len(ids),N);C=A if role<=2 else B;before=role%2==1
  for n in range(N+1):
   h=bisect_left(ids,n);d=(F(h,n)if n else D)if before else (F(len(ids)-h,N-n)if n<N else D)
   q=1+theta*lam*(d-D)/Q;assert q>0;C[n]*=q
 return A,B,roles
def marginal(r,A,B,roles,S):
 P=r['positions'];n=r['length'];N=len(P);K=[bisect_left(P,x)for x in range(n+1)]
 start=any(x<=2 for x in roles);end=any(x>2 for x in roles)
 if not roles:return S,S
 if not(start and end):
  z=r['start_marginal'] if start else r['end_marginal'];W=A if start else B
  L=[0]*(N+1);H=L.copy()
  for i,(l,h)in zip(K,z):L[i]+=l;H[i]+=h
  return sum(fl(l*q)for l,q in zip(L,W)),sum(ce(h*q)for h,q in zip(H,W))
 # General positive interval scan, each component's own actual prior
 # normalizer already incorporated in coef. Whole all-span sum.
 Zlo=Zhi=0;v=r['uniform'];haz=r['hazards']
 for SA,EB,coef in r['components']:
  l=h=0;z0=z1=0
  for j in range(n+1):
   x=A[K[j]]*v if SA[j]else F(0);al=fl(S*x);ah=ce(S*x)
   if j==n:e0=l+al;e1=h+ah
   else:
    q=haz[j];p,d=q.numerator,q.denominator;e0=l*p//d;e1=(h*p+d-1)//d;l=l*(d-p)//d+al;h=(h*(d-p)+d-1)//d+ah
   if EB[j]:z0+=fl(B[K[j]]*e0);z1+=ce(B[K[j]]*e1)
  Zlo+=fl(coef[0]*z0);Zhi+=ce(coef[1]*z1)
 return Zlo,Zhi
def main(sec):
 t=time.monotonic();P=pickle.loads(Path('phase476_prequery_marginals.private.bin').read_bytes());name,default,routes,theta,gamma=pickle.loads(Path('phase478_best_route.private.bin').read_bytes())
 r=Reader(Path('phase449_fragment_query_origin.cp.private.bin').read_bytes());assert r.raw(4)==b'QFC1';lam=F(r.uint(),r.uint())
 R=[];D=[];Q=[];C=Counter();S=1<<44
 for r in P:
  A,B,roles=factor_arrays(r,lam,default,routes,theta);p0,p1=r['direct'];a0,a1=r['target_prior'];G=r['positions'];zlo,zhi=marginal(r,A,B,roles,S);assert 0<zlo<=zhi
  h0=h1=F(0)
  for s,e,l,h in r['hits']:
   v=A[bisect_left(G,s)]*B[bisect_left(G,e)];h0+=l*v;h1+=h*v
  q0,q1=F(zlo,S),F(zhi,S);assert 0<h0<=h1 and h0<=q1
  R.append((h0/p1,h1/p0));D.append((q0*a0/p1,q1*a1/p0));Q.append((q0,q1))
  C['frames']+=1;C['only_start']+=bool(roles)and all(x<=2 for x in roles);C['only_end']+=bool(roles)and all(x>2 for x in roles);C['both']+=any(x<=2 for x in roles)and any(x>2 for x in roles)
  if time.monotonic()-t>sec:raise TimeoutError('actual resource cap')
 Path('phase479_joint_query_ratios.private.bin').write_bytes(pickle.dumps((R,D,Q)));S0=1<<24;full=score(R,gamma,24);det=score(D,gamma,24);query=score(Q,gamma,24);fee=8*len(blob(wire(default,routes,theta,gamma)))
 O=fit_rate(D,24);U=min(x[3]for x in O)/S0;cpmin=8*len(blob(wire(default,routes,theta,F(1))))
 O.append((F(1),*score(D,F(1),24),0));best_det=dict(paid=[0.,0.],rate=[0,1],fee_bits=0,raw=[0.,0.])
 for g,l,h,_ in O:
  c=8*len(blob(wire(default,routes,theta,g)))
  if l/S0-c>best_det['paid'][0]:best_det=dict(paid=[l/S0-c,h/S0-c],raw=[l/S0,h/S0],rate=[g.numerator,g.denominator],fee_bits=c)
 linked=[x/S0 for x in full];detach=[x/S0 for x in det];q=[x/S0 for x in query];R0=dict(scope='actual source complete prequery joint proper latent span and matched independently redrawn prior span, same query marginal and renderer, fixed actual theta/causal route, exact all outer detached rate upper; neutral old RNS6 at outer gate0, no heldout/free MAP/generalization claim',counts=dict(C),candidate=name,theta=[theta.numerator,theta.denominator],gamma=[gamma.numerator,gamma.denominator],joint_raw=linked,joint_paid=[x-fee for x in linked],query_raw=q,conditional_answer_gain=[linked[0]-q[1],linked[1]-q[0]],detached_same_gate_raw=detach,detached_same_gate_conditional_answer_gain=[detach[0]-q[1],detach[1]-q[0]],detached_best=best_det,all_detached_outer_raw_upper=U,all_detached_outer_paid_upper=max(0.,U-cpmin),strict_linked_over_detached=linked[0]-fee>max(0.,U-cpmin),seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path('phase479_joint_query_full_fit.json').write_text(json.dumps(R0,indent=2));print(json.dumps(R0))
if __name__=='__main__':main(float(sys.argv[1]))
