"""Exact positive directed endpoint marginals of actual proper prequery
prior. Input-only prior, contextual STOP, fixed direct boundary bank.
No query/target observation used for prior marginals.
"""
from pathlib import Path
from fractions import Fraction as F
import pickle,json,time,resource
from phase461_joint_boundary_panel import fl,ce
def main():
 t=time.monotonic();P=pickle.loads(Path('phase475_prequery_interval_packet.private.bin').read_bytes());S=1<<44;mx=0
 for r in P:
  n=r['length'];H=r['hazards'];v=r['uniform'];sl=[0]*(n+1);sh=sl.copy();el=sl.copy();eh=sl.copy();vl=fl(v*S);vh=ce(v*S)
  for A,B,coef in r['components']:
   V0=[0]*(n+1);V1=V0.copy();V0[n]=V1[n]=S*int(B[n])
   for j in range(n-1,-1,-1):
    h=H[j];V0[j]=fl(h*int(B[j])*S+(1-h)*V0[j+1]);V1[j]=ce(h*int(B[j])*S+(1-h)*V1[j+1])
   l=h=0
   for j in range(n+1):
    al=vl if A[j]else 0;ah=vh if A[j]else 0
    if j==n:e0=l+al;e1=h+ah;z0=V0[n];z1=V1[n]
    else:
     q=H[j];p,d=q.numerator,q.denominator;e0=l*p//d;e1=(h*p+d-1)//d;l=l*(d-p)//d+al;h=(h*(d-p)+d-1)//d+ah;z0=V0[j+1];z1=V1[j+1]
    if B[j]:el[j]+=fl(e0*coef[0]);eh[j]+=ce(e1*coef[1])
    sl[j]+=fl(F(al*z0,S)*coef[0]);sh[j]+=ce(F(ah*z1,S)*coef[1])
  assert sum(sl)<=S<=sum(sh)and sum(el)<=S<=sum(eh)
  r['marginal_grid']=S;r['start_marginal']=tuple(zip(sl,sh));r['end_marginal']=tuple(zip(el,eh))
  mx=max(mx,sum(sh)-sum(sl),sum(eh)-sum(el))
 Path('phase476_prequery_marginals.private.bin').write_bytes(pickle.dumps(P))
 O=dict(scope='actual all1000 normalized prequery raw prior start/end boxes, input-only, positive direct forward/backward flow; no target metadata or heldout',frames=len(P),grid_bits=44,max_total_interval_grid_ticks=mx,seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path('phase476_prequery_marginals.json').write_text(json.dumps(O,indent=2));print(json.dumps(O))
if __name__=='__main__':main()
