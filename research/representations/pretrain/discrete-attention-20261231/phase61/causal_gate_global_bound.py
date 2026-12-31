"""Certified comparison to every native global CIC1 gate at fixed K
using positive edgewise chart boxes. No data access. Bound only (not
claiming global continuous marginal concavity)."""
from causal_gate_native import *
from causal_gate_fit import global_model
from collections import Counter
from time import perf_counter


def dominates_global(E,context,seconds,*,node_cap=None):
 t=perf_counter();end=t+seconds;M=unpack(context.wire(),E.base);M.K=E.K;P=E.score(M,deadline=end);a,b=endpoints(P);C=len(M.wire());G=len(global_wire(E.base,E.K,(1,1)));D=U64;L=Counter();upper=None;Q=[(0,D-1,None)];off=E.score(global_model(M,(1,0)),deadline=end);off_lo,off_hi=endpoints(off);L['exact_scores']=1
 # Compare against unwrapped CTQ OFF, not charged wrapper for rate0.
 noff=dyadcmp(a,(off_hi[0],off_hi[1]+8*(C-len(E.base))))>0
 def compare(R):
  nonlocal upper
  x,y=endpoints(R);z=(y[0],y[1]+8*(C-G));return dyadcmp(z,a)
 def account(R):
  nonlocal upper
  _,y=endpoints(R);x=(y[0],y[1]-8*G)
  if upper is None or dyadcmp(x,upper)>0:upper=x
 while Q:
  if perf_counter()>=end or node_cap is not None and L['nodes']>=node_cap:break
  l,h,R=Q.pop();L['nodes']+=1
  if R is None:
   try:R=E.score(global_model(M,odds((D-l,l))),global_model(M,odds((D-h,h))),deadline=end);L['box_scores']+=1
   except Refuse:Q.append((l,h,None));break
  if compare(R)<0:L['excluded']+=1;account(R);continue
  if h-l<=1:
   # This grid cell need not identify a unique rational U64 denominator.
   # Keep unresolved if interval width not enough, never false exclude.
   Q.append((l,h,R));break
  m=(l+h)//2;Q.append((l,m,None));Q.append((m,h,None))
 # Bound if complete; if capped, omitted cells may still exceed candidate.
 if not Q and noff:
  off_paid=(off_hi[0],off_hi[1]-8*len(E.base));upper=off_paid if upper is None or dyadcmp(off_paid,upper)>0 else upper
  p=32;S=1<<p;lo=F(mantissa_bounds(a[0],p)[0],S)+a[1]-8*C;hi=F(mantissa_bounds(upper[0],p)[1],S)+upper[1];margin=lo-hi
 else:margin=None
 return dict(complete=not Q and noff,strictly_beats_all_global=not Q and noff,off_excluded=noff,all_native_gate_totals_max=U64,minimum_global_bytes=G,context_bytes=C,remaining_boxes=len(Q),margin_lower_bits=None if margin is None else str(margin),seconds=perf_counter()-t,**dict(L),scope='same actual fixed K/base and one raw external-length sequence; all proper native U64 global gate odds, not alternate K or architecture')
