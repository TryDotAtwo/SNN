"""Joint source assembly/active-mask route selection over learned modules.
Reuse exact source event masses; every candidate has actual portable fee.
Causal modules are fixed source-learned ABI, no evaluator domain/frame IDs.
"""
from mixed_frame_phase73_mix import *
from semantic_shared_renewal_batch import BatchPrepared,Unresolved
from raw_semantic_gate_select_world import logR
from raw_semantic_prompt_affine_assay import logb
from hashlib import sha256
from itertools import combinations,product
from time import perf_counter
import json,sys

def h(z):return sha256(z).hexdigest()
def avail():return int(next(x.split()[1]for x in open('/proc/meminfo')if x.startswith('MemAvailable:')))*1024//2
def upper_bit(v):return logb(F(v))[1]
def rule_identity(F0,j):r=F0.decoded_rules[j];return F0.modules[r.module],r.marker,r.trim,r.mode,r.app
def subframe(M,R):return build_frame(M.base,M.modules,tuple(M.decoded_rules[j]for j in R),(1,1))
def remap_events(Q,M,N):
 I={rule_identity(N,j):j for j in range(len(N.rules))};T={j:I[rule_identity(M,j)]for j in range(len(M.rules))if rule_identity(M,j)in I};return {i:{T[j]:v for j,v in a.items()if j in T}for i,a in Q.items()if any(j in T for j in a)}
def score_batch(P,B,models,heads,offers,end,mem):
 rows=[];stats=[];unresolved=[]
 def rec(O):
  if not O:return
  if perf_counter()>=end:unresolved.extend(O);return
  try:q,s=P.batch(heads,[(i,a,b,fee)for i,a,b,fee in O],min(mem,avail()),max(.001,end-perf_counter()),'auto');stats.append(s)
  except Unresolved:
   if len(O)==1 or perf_counter()>=end:unresolved.extend(O);return
   k=len(O)//2;rec(O[:k]);rec(O[k:]);return
  for (i,a,b,fee),v in zip(O,q):
   M=model_gate(models[i],a,b);z=M.wire();assert fee==len(z)-len(B);x=logR(v['relative_paid']);rows.append(dict(index=i,gate=[a,b],bytes=len(z),paid_gain=list(map(float,x)),paid_exact=list(map(str,x)),sha=h(z)));print(rows[-1],flush=True)
 rec(offers);return rows,stats,unresolved

def better(a,b):return b is None or F(a['paid_exact'][0])>F(b['paid_exact'][1])
def main():
 t=perf_counter();raw=Path('mixed_frame_phase73_fit.raw').read_bytes();J=json.load(open('mixed_frame_phase73_raw_ppm_result.json'));d=J['base'];k=J['best'];B=Path('mixed_frame_phase73_raw_ppm_copy.bin').read_bytes();assert h(B)==J['copy_sha'];C=json.load(open('mixed_frame_phase73_fit_meta.json'));assert h(raw)==C['raw_sha'];best={};paths={};sources=[]
 for pref in ('mixed_frame_phase73_byte_score','mixed_frame_phase73_index_score'):
  f=pref+'_result.json'
  if not Path(f).exists():continue
  V=json.load(open(f));sources.append(f)
  for m,r in V['best'].items():
   if better(r,best.get(m)):best[m]=r;paths[m]=pref+'_module_'+m+'_selected.bin'
 mods=[];R=[]
 for m in sorted(best):
  Z=Frame.read(Path(paths[m]).read_bytes());assert h(Z.wire())==best[m]['sha'] and len(Z.modules)==len(Z.rules)==1;r=Z.decoded_rules[0];i=len(mods);mods.append(Z.modules[0]);R.append(Rule(i,r.marker,r.trim,r.mode,r.app))
 master=build_frame(B,tuple(mods),tuple(R));u=perf_counter();Q=events(raw,master);event_time=perf_counter()-u;full_ns,full_meta=ledger(Q);print('master',full_meta,'events seconds',event_time,flush=True);models=[];heads=[];meta=[];G=((1,127),(1,16383),(1,1),(127,1));offers=[]
 for n in range(2,len(master.rules)+1):
  for R in combinations(range(len(master.rules)),n):
   M=subframe(master,R);ns,s=ledger(Q,subset=set(R));i=len(models);models.append(M);heads.append(ns);meta.append(dict(rule_subset=R,**s));
   for a,b in G:offers.append((i,a,b,len(model_gate(M,a,b).wire())-len(B)))
 mem=avail();budget=83.846*len(raw)/Path('clutrr_phase68_fit.raw').stat().st_size;prepare_start=perf_counter();P=BatchPrepared('./libsemantic_shared_renewal_batch.so',raw,d['depth'],d['capacity'],k['K'],k['a'],k['b'],mem,budget);start=perf_counter();end=start+budget;rows,stats,ref=score_batch(P,B,models,heads,offers,end,mem);inc=None;chosen=None
 for m,r in best.items():
  if better(r,inc):inc=dict(r,kind='single',source_module=m);chosen=Frame.read(Path(paths[m]).read_bytes())
 for r in rows:
  if better(r,inc):inc=dict(r,kind='combined');chosen=model_gate(models[r['index']],*r['gate'])
 assert chosen;route_rows=[];route_stats=[];route_ref=[];route_meta=[];out=chosen;mask_info={};route_complete=False
 if len(chosen.rules)>1 and perf_counter()<end:
  Z=remap_events(Q,master,chosen);ns,s=ledger(Z);masks={int(m):n for m,n in s['masks'].items()if int(m).bit_count()>1};mask_info={str(m):n for m,n in masks.items()};active=[];excluded=[]
  for m,n in sorted(masks.items()):
   k0=m.bit_count();row_min=len(put(m))+k0 # each actual weight at least one byte
   if n*upper_bit(k0)<=8*row_min:excluded.append(dict(mask=m,events=n,upper=str(n*upper_bit(k0)),row_fee=row_min));continue
   active.append(m)
  opts=[]
  for m in active:
   k0=m.bit_count();opts.append((None,)+tuple(tuple(int(i==j)for i in range(k0))for j in range(k0)))
  A=[];H=[];V=[];seen={};R=[]
  for vals in product(*opts):
   if not any(v is not None for v in vals):continue
   W={m:w for m,w in zip(active,vals)if w is not None};M=FrameMix(chosen,W);q,meta0,ex=ledger(Z,W,exact=True);f=h(ex);old=seen.get(f)
   if old is not None:
    assert H[old][1]==ex
    if len(M.wire())<len(A[old].wire()):A[old]=M;V[old]=dict(routes={str(k):v for k,v in W.items()},**meta0)
    continue
   i=len(A);seen[f]=i;A.append(M);H.append((q,ex));V.append(dict(routes={str(k):v for k,v in W.items()},**meta0))
  # Actual finite product of source-observed availability masks. At this
  # stage hold chosen actual gate fixed, then offer other gates to winner.
  HH=[q for q,ex in H];a,b=chosen.gate;O=[(i,a,b,len(M.wire())-len(B))for i,M in enumerate(A)];route_rows,route_stats,route_ref=score_batch(P,B,A,HH,O,end,mem);route_meta=V
  for r in route_rows:
   if better(r,inc):inc=dict(r,kind='route');out=A[r['index']]
  if isinstance(out,FrameMix) and perf_counter()<end:
   ns,_=ledger(Z,out.routes);O=[(0,a,b,len(model_gate(out,a,b).wire())-len(B))for a,b in G if (a,b)!=out.gate];rr,ss,rf=score_batch(P,B,[out],[ns],O,end,mem);route_rows.extend(dict(x,gate_refine=True)for x in rr);route_stats.extend(ss);route_ref.extend(rf)
   for r in rr:
    if better(r,inc):inc=dict(r,kind='route_gate');out=model_gate(out,*r['gate'])
  route_complete=not route_ref;mask_info={'observed_multi_masks':mask_info,'safe_excluded':excluded,'offered':len(A)}
 P.close();cp=out.wire();assert h(cp)==inc['sha'];Path('mixed_frame_phase73_combined_selected.bin').write_bytes(cp);# exact source replay only final selected candidate (no heldout/oracle).
 z,check=out.table(raw);F0=out.frame if isinstance(out,FrameMix)else out;expected,_=ledger(remap_events(Q,master,F0),out.routes if isinstance(out,FrameMix)else None);assert z==expected;Path('mixed_frame_phase73_combined_selected.nsl').write_bytes(z);O=dict(scope='source exact offered multi-module assembly and active-mask uniform/one-hot route, no global optimum or evaluator frame labels',single_sources=sources,single_best=best,master=full_meta,event_seconds=event_time,subset_meta=meta,subset_rows=rows,subset_stats=stats,subset_unresolved=len(ref),routing_masks=mask_info,routing_meta=route_meta,routing_rows=route_rows,routing_stats=route_stats,routing_unresolved=len(route_ref),routing_complete=route_complete,selected=inc,selected_source_replay=check,selected_ns_sha=h(z),prepare_seconds=start-prepare_start,assembly_seconds=prepare_start-u-event_time,seconds=perf_counter()-t);Path('mixed_frame_phase73_combined_result.json').write_text(json.dumps(O,indent=2));print('selected',inc,check,'seconds',O['seconds'],flush=True)
if __name__=='__main__':main()
