"""Actual index candidate anchor scoring with universal positive-path gate
ratio exclusion. All source modules/codes frozen from prior rule offers.
"""
from mixed_frame_phase73_score import *
from semantic_shared_renewal_io import nsl_counts
from raw_semantic_prompt_affine_assay import logb
if __name__=='__main__':
 t=perf_counter();raw=Path('mixed_frame_phase73_fit.raw').read_bytes();C=json.load(open('mixed_frame_phase73_fit_meta.json'));assert h(raw)==C['raw_sha'];J=json.load(open('mixed_frame_phase73_raw_ppm_result.json'));d=J['base'];k=J['best'];B=Path('mixed_frame_phase73_raw_ppm_copy.bin').read_bytes();assert h(B)==J['copy_sha'];meta=json.load(open('mixed_frame_phase73_index_rule_result.json'));V=meta['candidates'];models=[];heads=[];offers=[];I={};counts=[]
 for j,r in enumerate(V):
  U=Frame.read(Path(r['path']).read_bytes());M=Frame(B,U.modules,U.rules,(1,1));models.append(M);ns=Path(r['nsl']).read_bytes();assert h(ns)==r['ns_sha'];heads.append(ns);N,_=nsl_counts(ns);assert N==r['active'];counts.append(N);I[r['id']]=j;offers.append((j,1,1,len(M.wire())-len(B),r['id'],r['module']))
 old=json.load(open('mixed_frame_phase73_byte_score_result.json'))['best'];inc={int(m):r for m,r in old.items()};mem=avail();budget=83.846*len(raw)/Path('clutrr_phase68_fit.raw').stat().st_size;P=BatchPrepared('./libsemantic_shared_renewal_batch.so',raw,d['depth'],d['capacity'],k['K'],k['a'],k['b'],mem,budget);start=perf_counter();end=start+budget;A=score(P,raw,B,models,heads,offers,end,mem,'mixed_frame_phase73_index_anchor');excluded=[];live=[]
 for r in A['rows']:
  m=r['module'];old=inc.get(m)
  if old is None or F(r['paid_exact'][0])>F(old['paid_exact'][1]):inc[m]=r
 for r in A['rows']:
  i=I[r['id']];m=r['module'];N=counts[i];fee0=r['fee_bytes'];up0=F(r['paid_exact'][1]);b0=F(inc[m]['paid_exact'][0]);# arbitrary common gate path ratio <=2^N, minimum physical gate wire at 1:1.
  if up0+N<=b0:excluded.append(dict(id=r['id'],module=m,kind='all positive common gate',upper=str(up0+N)));continue
  for a,b in ((1,127),(1,16383),(127,1)):
   cp=Frame(B,models[i].modules,models[i].rules,(a,b)).wire();fee=len(cp)-len(B);g=F(b,a+b);v=max(2*g,2*(1-g),F(1));u=up0+8*(fee0-fee)+N*logb(v)[1]
   if u<=b0:excluded.append(dict(id=r['id'],module=m,gate=[a,b],upper=str(u)));continue
   live.append((i,a,b,fee,r['id'],m))
 L=score(P,raw,B,models,heads,live,end,mem,'mixed_frame_phase73_index_live');P.close();rows=A['rows']+L['rows'];best={}
 for r in rows:
  m=r['module'];old=best.get(m)
  if old is None or F(r['paid_exact'][0])>F(old['paid_exact'][1]):best[m]=r
 for m,r in best.items():i=I[r['id']];cp=Frame(B,models[i].modules,models[i].rules,tuple(r['gate'])).wire();assert h(cp)==r['sha'];Path('mixed_frame_phase73_index_score_module_'+str(m)+'_selected.bin').write_bytes(cp)
 O=dict(scope='exact source anchor and universal common-gate bound, actual incumbent byte rule, offered remaining gates only where possible',anchor=A,excluded=excluded,live=L,rows=rows,best=best,anchors_requested=len(offers),anchors_completed=A['completed'],unresolved_heads=A['unresolved'],other_gates_live=len(live),other_gates_completed=L['completed'],seconds=perf_counter()-t,prepare_seconds=start-t,memory=mem);Path('mixed_frame_phase73_index_score_result.json').write_text(json.dumps(O,indent=2));print('complete',A['completed'],len(excluded),L['completed'],{m:r['paid_gain']for m,r in best.items()},O['seconds'],flush=True)
