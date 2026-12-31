"""Actual source full raw code-paid scores, same selected PPM/COPY base.
No test. Finite offered gate menu, unresolved stays explicit.
"""
from phase75_sync_inside import *
from mixed_frame_phase73_score import BatchPrepared,logR,h,avail
from semantic_shared_renewal_batch import Unresolved
from time import perf_counter
from dataclasses import replace
import json,sys

def read(z):return WeightedModel.read(z)if z[:4]==b'SYN2'else Model.read(z)
def model(M,B,g):
 return WeightedModel(Model(B,M.grammar.marker,M.grammar.rules,g),M.weights)if isinstance(M,WeightedModel)else Model(B,M.marker,M.rules,g)
def main(phase):
 t=perf_counter();n=int(phase);p='phase75_scan'if n==75 else 'phase76_geo';raw=Path(p+'_fit.raw').read_bytes();meta=json.load(open(p+'_fit.raw.meta.json'));assert h(raw)==meta['raw_sha'];d=json.load(open(p+'_ppm_result.json'));assert d['accepted'];B=Path(p+'_ppm_copy.bin').read_bytes();assert h(B)==d['copy_sha'];k=d['best'];b=d['base'];mem=avail();budget=json.load(open('phase75_sync_acquisition.json'))['budget'];G=((1,16383),(1,127),(1,1),(127,1));models=[];heads=[];labels=[];offers=[];unresolved=[]
 if n==75:
  V={**{i:('phase75_sync_'+i,json.load(open('phase75_sync_source_ledger.json'))['arms'][i])for i in ('initial','inverse')},**{'weighted_'+i:('phase75_sync_weighted_'+i,json.load(open('phase75_sync_inside_source.json'))['arms'][i])for i in ('initial','inverse')}}
 else:V={i:('phase76_geo_'+i,json.load(open('phase76_geo_source_ledger.json'))['arms'][i])for i in ('known','anti','expanded')}
 for i,(path,j)in V.items():
  z=Path(path+'.head').read_bytes();M=read(z);ns=Path(path+'.nsl').read_bytes();assert h(z)==j['sha']and h(ns)==j['ns_sha'];
  if j.get('unresolved',0):unresolved.append(dict(arm=i,reason='incomplete full parser'));continue
  a=len(models);models.append(M);heads.append(ns);labels.append(i)
  for g in G:offers.append((a,*g,len(model(M,B,g).wire())-len(B)))
 P=BatchPrepared('./libsemantic_shared_renewal_batch.so',raw,b['depth'],b['capacity'],k['K'],k['a'],k['b'],mem,budget);start=perf_counter();end=start+budget;rows=[];stats=[];best=None;selected=None
 def rec(O):
  nonlocal best,selected
  if not O:return
  if perf_counter()>=end:unresolved.extend(O);return
  try:R,S=P.batch(heads,O,min(mem,avail()),max(.001,end-perf_counter()),'auto');stats.append(S)
  except Unresolved:
   if len(O)<=1 or perf_counter()>=end:unresolved.extend(O);return
   a=len(O)//2;rec(O[:a]);rec(O[a:]);return
  for (i,a,b,f),v in zip(O,R):
   M=model(models[i],B,(a,b));z=M.wire();assert f==len(z)-len(B);iv=logR(v['relative_paid']);r=dict(arm=labels[i],gate=[a,b],bytes=len(z),paid_exact=list(map(str,iv)),paid_gain=list(map(float,iv)),raw_gain_before_fee=list(map(float,[x+8*f for x in iv])),sha=h(z));rows.append(r);print(r,flush=True)
   if best is None or iv[0]>F(best['paid_exact'][1]):best=r;selected=z
 rec(offers);P.close()
 if selected is not None:Path(p+'_selected.bin').write_bytes(selected)
 # Literal dictionary all-gate exclusion from absolute raw likelihood <=1.
 rr=tuple(sorted(bytes.fromhex(x)for x in json.load(open(('phase75_sync_literal'if n==75 else 'phase76_geo_literal')+'_rules.json'))));L=Model(B,b'\n',rr,(1,1));fee=8*(len(L.wire())-len(B));nll=list(map(F,d['base']['raw_NLL']));paidcopy=list(map(F,d['best']['paid_gain']));# paid copy gain is raw difference minus CP delta.
 rawdiff=paidcopy[0]+8*(len(B)-d['base']['bytes']);base_upper=nll[1]-rawdiff;lit=dict(bytes=len(L.wire()),incremental_fee_bits=fee,absolute_likelihood_upper_gain=float(base_upper),safe_excluded_all_gates=fee>base_upper)
 J=dict(scope='actual source whole raw paid code, finite four historical gate offers, no test; dictionary safe upper',source_sha=h(raw),baseline_sha=h(B),literal_bound=lit,rows=rows,stats=stats,unresolved=unresolved,selected=best,accepted=bool(best and F(best['paid_exact'][0])>0),prepare_seconds=start-t,seconds=perf_counter()-t);Path(p+'_score_result.json').write_text(json.dumps(J,indent=2));print('complete',best,lit,J['seconds'],flush=True)
if __name__=='__main__':main(sys.argv[1])
