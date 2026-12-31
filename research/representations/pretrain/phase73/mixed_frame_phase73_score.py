"""Actual source code-paid raw score of offered unannotated frame laws.
Batched positive outward SIO, no heldout/oracle. Resource-limited menu.
"""
from mixed_frame_phase73_model import *
from semantic_shared_renewal_batch import BatchPrepared,Unresolved
from raw_semantic_gate_select_world import logR
from hashlib import sha256
from time import perf_counter
from fractions import Fraction as F
import json,sys

def h(z):return sha256(z).hexdigest()
def avail():return int(next(x.split()[1]for x in open('/proc/meminfo')if x.startswith('MemAvailable:')))*1024//2

def score(P,raw,B,models,heads,offers,end,mem,out):
 rows=[];stats=[];best={};done=0;refused=[];# Exact source offered finite gate menu, no invented optimization.
 def run(offers):
  nonlocal done
  if not offers:return
  if perf_counter()>=end:refused.extend(offers);return
  C=[(i,a,b,fee)for i,a,b,fee,id,module in offers]
  try:W,S=P.batch(heads,C,min(mem,avail()),max(.001,end-perf_counter()),'auto');stats.append(S)
  except Unresolved as e:
   # No false partial scores. Split only unresolved live menu if resource
   # still available; preserve actual source ordering and all fees.
   if len(offers)==1 or perf_counter()>=end:refused.extend(offers);return
   k=len(offers)//2;run(offers[:k]);run(offers[k:]);return
  for (i,a,b,fee,id,module),q in zip(offers,W):
   iv=logR(q['relative_paid']);M=Frame(B,models[i].modules,models[i].rules,(a,b));cp=M.wire();assert fee==len(cp)-len(B);r=dict(id=id,module=module,gate=[a,b],bytes=len(cp),fee_bytes=fee,paid_exact=list(map(str,iv)),paid_gain=list(map(float,iv)),raw_gain_before_fee=list(map(float,[x+8*fee for x in iv])),sha=h(cp));rows.append(r);done+=1;print(r,flush=True)
   if module not in best or iv[0]>F(best[module]['paid_exact'][1]):best[module]=r;Path(f'{out}_module_{module}_selected.bin').write_bytes(cp)
 run(offers)
 return dict(scope='actual code-paid source raw score for offered finite menu, directed intervals, no global optimum',rows=rows,best=best,batch_stats=stats,requested=len(offers),completed=done,unresolved=len(refused),refused_offers=refused)

def main(result,out):
 t=perf_counter();raw=Path('mixed_frame_phase73_fit.raw').read_bytes();J=json.load(open('mixed_frame_phase73_raw_ppm_result.json'));d=J['base'];k=J['best'];assert J['accepted'];B=Path('mixed_frame_phase73_raw_ppm_copy.bin').read_bytes();meta=json.load(open(result));V=meta['candidates'];models=[];heads=[];offers=[];gates=((1,127),(1,16383),(1,1),(127,1));
 for j,r in enumerate(V):
  U=Frame.read(Path(r['path']).read_bytes());M=Frame(B,U.modules,U.rules,(1,1));models.append(M);ns=Path(r['nsl']).read_bytes();assert h(ns)==r['ns_sha'];heads.append(ns)
  for a,b in gates:
   cp=Frame(B,M.modules,M.rules,(a,b)).wire();offers.append((j,a,b,len(cp)-len(B),r['id'],r['module']))
 mem=avail();budget=83.846*len(raw)/Path('clutrr_phase68_fit.raw').stat().st_size;P=BatchPrepared('./libsemantic_shared_renewal_batch.so',raw,d['depth'],d['capacity'],k['K'],k['a'],k['b'],mem,budget);start=perf_counter();O=score(P,raw,B,models,heads,offers,start+budget,mem,out);P.close();O.update(base_bytes=len(B),memory=mem,native_budget=budget,prepare_seconds=start-t,seconds=perf_counter()-t);Path(out+'_result.json').write_text(json.dumps(O,indent=2));print('complete',O['completed'],O['unresolved'],{k:r['paid_gain']for k,r in O['best'].items()},O['seconds'],flush=True)
if __name__=='__main__':main(*sys.argv[1:])
