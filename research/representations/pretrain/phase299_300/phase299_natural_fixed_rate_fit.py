"""Actual same natural TRAIN causal grouped fixed rate learning.
Boundary only is mandatory strongest matched control; complete directed
source point + actual canonical model fee; no heldout/runtime claim.
"""
import sys,json,time,resource
from pathlib import Path
from phase294_natural_evidence_preflight import setup
from causal_evidence_training import RoleSource,Machine,FixedModel
from causal_evidence_rates import Panel,fixed_ratio_rows
from predictive_state_operations import ticks
def run(sec,records):
 d=setup(sec,records);t=d['t'];Z=d['Z'];L=d['L'];W=d['W'];bits=d['bits']
 with RoleSource(d['base'],d['rli'],d['lengths'],bits,L,W,d['source'],d['old'],trusted=True)as P:
  assert P.tag_certified
  M=(Machine.boundary(),Machine.previous(P.k,True,False))
  with Panel(P,M)as Q:
   Q.run();rows=[];winner=None
   for k,m in enumerate(M):
    A=Q.fixed(m);v=A['best'];cp=v['cp'];assert FixedModel.read(cp)==v['model'];fee=8*(len(cp)-len(P.base))*Z
    # Actual independent decoded fixed law source re-score using original
    # exact directed role/base ratio, not 24-bit contrast boxes.
    a=b=0
    for l,h in fixed_ratio_rows(P,cp):a+=ticks(l,bits)[0];b+=ticks(h,bits)[1]
    assert max(a,v['raw'][0])<=min(b,v['raw'][1])
    paid=(max(a,v['raw'][0])-fee,min(b,v['raw'][1])-fee)
    z=dict(kind='boundary_only'if not k else 'previous_observed_evidence',cp_bytes=len(cp),magic=cp[:4].decode(),fee_bits=fee/Z,rate_assignment=[str(v['model'].rates[j])for j in v['model'].assignment],groups=A['groups'],raw_directed_bits=[a/Z,b/Z],paid_directed_bits=[p/Z for p in paid],all_rate_raw_upper_bits=A['upper']/Z,visited=A['visited'],reason=A['reason'],verified=True,points=[dict(group=g,events=Q.groups[j].n,offers=len(Q.groups[j].points),best_rate=str(max(Q.groups[j].points.values(),key=lambda p:p.raw[0]).rate),raw_upper_bits=Q.groups[j].upper/Z)for g,j in Q.members[m].items()]);rows.append(z)
    Path('phase299_natural_'+z['kind']+'.private.bin').write_bytes(cp)
    if winner is None or paid[0]>winner[0]:winner=(paid[0],z['kind'],cp)
   return dict(scope='actual complete natural TRAIN same causal earlier evidence and simple field-start control, fixed per-group rates, actual physical CP and independent original ledger score; no heldout or full runtime claim',events=P.N,fields=len(P.lengths),unique_occurrence_groups=len(Q.groups),results=rows,paid_best=winner[1],seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase299_natural_fixed_rate_fit.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
