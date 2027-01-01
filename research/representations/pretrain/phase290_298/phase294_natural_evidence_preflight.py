"""Actual natural TRAIN same accepted proper JML evidence-stream source.
No independent test or current-target contextual routing.
"""
import json,sys,time,resource,hashlib,base64
from pathlib import Path
from joint_latent_parse import Limits,Refused
from predictive_state_operations import Work
from causal_evidence_training import RoleSource,quantized_rates
def setup(sec,records):
 t=time.perf_counter();base=Path('phase192_natural_local_local.private.bin').read_bytes();rli=Path('phase192_natural_local_ratio.private.bin').read_bytes();src=Path('phase183_wikitext_inputs.private.jsonl');meta=json.loads(Path('phase183_wikitext_source.json').read_text());raw=Path('phase183_wikitext_input.private.raw');assert hashlib.sha256(raw.read_bytes()).hexdigest()==meta['sha256']
 A=tuple(tuple(base64.b64decode(r[k],validate=True)for k in ('source','query'))for r in map(json.loads,src.open()))
 lengths=tuple(len(v)for r in A for v in r);assert len(lengths)==meta['fields'] and sum(lengths)==meta['bytes']
 source=hashlib.sha256(src.read_bytes()).hexdigest();old=hashlib.sha256(base).hexdigest();L=Limits(sys.maxsize,records,sec);W=Work(sys.maxsize,records,sec);bits=24;Z=1<<bits
 return locals()
def run(sec,records):
 d=setup(sec,records);t=d['t'];Z=d['Z'];L=d['L'];W=d['W'];bits=d['bits']
 with RoleSource(d['base'],d['rli'],d['lengths'],bits,L,W,d['source'],d['old'],trusted=True) as P:
  R=[P.screen(M)for M in P.initial_machines()];rates=quantized_rates(P.g,R)
  rows=[]
  for x in R:
   m=x['machine'];row=dict(reset=m.reset,phase=m.phase,uses_evidence=m.uses_tag,events=x['events'],groups=x['groups'],raw_all_rate_upper_bits=x['upper']/Z,operation_descriptor_bytes=len(m.wire()),group_rows=[dict(group=k,events=n,raw_U_bits=u/Z,alpha_upper_proposal=str(a))for k,(n,u,a)in x['rows'].items()]);rows.append(row)
  return dict(scope='actual complete natural TRAIN prequential per-group fixed-rate continuous upper, causal previous observed evidence and field phase only; not adaptive posterior optimum or paid model',events=P.N,fields=len(d['lengths']),bytes=sum(d['lengths']),old_initial_bytes=len(P.base),old_rate=str(P.g),threshold=P.k,tag_certified=P.tag_certified,conditional_groups=rows,rate_proposals=len(rates),seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase294_natural_evidence_preflight.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
