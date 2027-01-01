"""Actual strongest natural ECF1 centered latent state source preflight.
No heldout, arbitrary model priors, or parameter sweep.
"""
from pathlib import Path
from fractions import Fraction as F
import json,sys,time,resource
from phase294_natural_evidence_preflight import setup
from causal_evidence_training import RoleSource
from latent_evidence_coupling import Tape,Dispatch
def serial(x):
 if isinstance(x,F):return str(x)
 if isinstance(x,dict):return {k:serial(v)for k,v in x.items()}
 if isinstance(x,(tuple,list)):return [serial(v)for v in x]
 return x
def run(sec,records):
 d=setup(sec,records);t=d['t'];Z=d['Z'];L=d['L'];W=d['W'];bits=d['bits'];cp=Path('phase299_natural_previous_observed_evidence.private.bin').read_bytes()
 with RoleSource(d['base'],d['rli'],d['lengths'],bits,L,W,d['source'],d['old'],trusted=True)as P:
  with Tape(P,cp,Dispatch(mode=1,reset=True))as T:
   R=T.report();v=R['direction'];a=R['amplitude'];out=dict(scope='actual natural TRAIN centered hidden sign relative to strongest ECF1, same old detached redraw exactly neutral, source coefficient and proper exact directed filter point only; no actual portable physical CP yet',events=T.N,old_bytes=len(cp),report=serial(R),seconds=time.perf_counter()-t)
   if v is not None and a is not None:
    q=T.score(v['beta'],a['epsilon']);out.update(actual_raw_point_bits=[x/Z for x in q['raw']],analytic_raw_certificate_bits=[x/Z for x in a['raw']],max_mean_width=q['max_mean_width'],complete=q['complete'])
   else:out.update(complete=True,actual_raw_point_bits=None)
   out.update(seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);return out
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase303_latent_coupling_preflight.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
