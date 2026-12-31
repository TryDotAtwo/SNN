"""Bounded additional TRAIN-only direct all-use proposal search, before
any rule10 heldout. Reuses authorized immutable grouped descriptor CP.
"""
import json,sys,hashlib,resource
from pathlib import Path
from time import perf_counter
from fractions import Fraction as F
from graphlog_assay import Lookup,sha
from binary_composition_learning import decode
from grouped_composition_learner import exact_laws,gain_bag
from grouped_directional_search import search
from graphlog_full_refine import fit_partial_grouped
from big_factor_log_intervals import bounded

def main():
 start=perf_counter();R=json.load(open('graphlog_rule10_full.json'));Z=json.load(open('graphlog_rule10_seed.json'));budget=R['budget'];limit=start+max(0.,budget-R['total_seconds']);models=dict(R['models']);M=decode(Path(models['full_composition']['path']).read_bytes());L=Lookup.read(Path(models['full_lookup']['path']).read_bytes());D=L.rows;assert sum(sum(c)for c in D.values())==5000==R['train_rows']
 # Prior actual complete partial-gate and final grouped replay cost as
 # empirical reserve for any changed final bank. No claim hard timing.
 reserve=R['partial'].get('seconds',0)+sum(x.get('seconds',0)for x in R['final_exact_scores'].values());sec=max(0.,limit-perf_counter()-reserve)
 X,H=search(M,D,sec,8);out=dict(scope='additional full TRAIN grouped exact whole-score search within prereg budget, no TEST',directional=H,prior_total=R['total_seconds'],budget=budget,estimated_final_reserve=reserve)
 if X.wire()!=M.wire():
  w=X.wire();p='graphlog_rule10_directional.full_composition.bin';Path(p).write_bytes(w);models['full_composition']=dict(path=p,bytes=len(w),sha256=sha(w))
  V,K=fit_partial_grouped(X,D,max(0.,limit-perf_counter()));out['new_partial']=K
  if K['status'].startswith('complete'):
   w=V.wire();p='graphlog_rule10_directional.partial_proof.bin';Path(p).write_bytes(w);models['partial_proof']=dict(path=p,bytes=len(w),sha256=sha(w))
  else:out['partial_note']='retained initial same-bank proof candidate, new bank gate unresolved'
  seed=decode(Path(models['composition']['path']).read_bytes());A,j=exact_laws(seed,D,limit);B,k=exact_laws(X,D,limit)
  if A is not None and B is not None:
   l,u,t=bounded(gain_bag(D,B,A,len(X.wire())-len(seed.wire())),F(1));out['full_vs_seed_paid_gain_bits']=[str(l),str(u)]
 out.update(models=models,total_seconds=R['total_seconds']+perf_counter()-start,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('graphlog_rule10_directional.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,sort_keys=True))
if __name__=='__main__':main()
