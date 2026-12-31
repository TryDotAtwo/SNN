"""Compute prequential raw law, unchanged predictor, fixed-rate comparator and hindsight oracle.
Input corpus selection and limits documented in accompanying note. No neural optimizer or test fit.
"""
import math,time,collections
from universal_confidence import score_doc
from raw_parametric_retrieval_eval import trace
from raw_parametric_retrieval_deploy import Decoder
def report(pscs):
 total=collections.Counter();peakw=0.;reg=0.;slack=-math.inf;gd=-math.inf;t=time.perf_counter();docn=0;max_t=0
 for ps,cohort in pscs:
  if not ps:continue
  docn+=1;max_t=max(max_t,len(ps));z=score_doc(ps,256,cohort);total.update(z);peakw=max(peakw,z['peak_cells']);reg=max(reg,z['spike_regret']);slack=max(slack,z['hindsight_regret']-z['hindsight_bound']);gd=max(gd,z['spike_regret']-z['n_scopes']*math.log(2))
 return dict(bpb={k:-total[k]/math.log(2)/total['nd'] for k in ('native','fixed','spike','slab','hindsight')},weighted_hindsight_alpha=total['alpha_star_weighted_sum']/total['nd'],documents=docn,raw_bytes=total['nd'],max_doc=max_t,n_scopes=total['n_scopes'],rows=total['work'],peak_posterior_coeffs=peakw,max_native_regret_nats=reg,max_noharm_excess_nats=gd,max_general_bound_excess_nats=slack,wall_for_guard_controls_s=time.perf_counter()-t)
def raw_profiles(ds,bg,K,wire):
 result=[]
 for d in ds:
  l=trace(bg,d,K);base=Decoder(wire);a=[];g=[]
  for x,lp in zip(d,l):
   g.append(int(bool(base.live)));a.append(math.exp(base.observe(x,lp)))
  result.append((a,g))
 return result
