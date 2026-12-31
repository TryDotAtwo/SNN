"""Same-source generic causal identity-copy comparator. No old corpus CP/rates."""
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import json,hashlib,resource,math
from phase102_causal_provider import provider_wire,provider_read,NativeProvider,Unresolved
from phase109_direct_provider import direct_wire
from training_dgr_refit_runner import fit,compare_endpoint,report
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 t=perf_counter();end=t+1200;cap=4175609856
 basep=Path('phase123_wikitext_smoothed_selected.bin');base=basep.read_bytes()
 rawp=Path('phase123_wikitext_train.raw');metap=Path('phase123_wikitext_train_meta.json');meta=json.loads(metap.read_text());raw=rawp.read_bytes()
 assert sha(raw)==meta['sha'];N=len(raw)
 # Both generic relative and direct rates <= 1/(2N), so total
 # literal-only penalty <= N*log(1+2r) <= 1 nat. No old-source parameter.
 den=1<<(2*max(1,N)-1).bit_length();prefix='phase123_wikitext_dgr';best=base;lo=hi=(1,0);best_name='OFF/FNG'
 stages=[];unresolved=[]
 def save(status):
  Path(prefix+'.bin').write_bytes(best)
  R={'scope':'same-source native causal identity-copy programs0/1, generic dyadic source-length seed and relative/direct source refit, actual code and strict paid source score; no transferred corpus CP or heldout','source_sha':meta['sha'],'source':{'sha256':meta['sha'],'bytes':N,'docs':meta['docs']},'base_sha':sha(base),'base_bytes':len(base),'cp_sha256':sha(best),'cp_sha':sha(best),'cp_bytes':len(best),'selected':best_name,'paid_ratio_interval':[lo,hi],'seed_rate':[1,den],'stages':stages,'unresolved':unresolved,'status':status,'seconds':perf_counter()-t,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
  Path(prefix+'.json').write_text(json.dumps(R,indent=2,default=str))
 def admit(cp,r,name):
  nonlocal best,lo,hi,best_name
  l,h=r['paid']
  if compare_endpoint(l,hi)>0:
   best=cp;lo,hi=l,h;best_name=name
  elif compare_endpoint(h,lo)>0:unresolved.append(name+' paid interval overlap')
  save('strict source incumbent; finite offered program menu incomplete')
 save('initial exact OFF')
 for idx,k in enumerate((0,1)):
  remain=end-perf_counter()
  if remain<=0:unresolved.append('program'+str(k)+' source resource');break
  # Fair initial two-branch time allocation, unused wall carried forward.
  seconds=remain/(2-idx);sp=Path(prefix+f'_seed{k}.bin');W=provider_wire(base,den,{k:1});seed=direct_wire(W,1,den);sp.write_bytes(seed);q0=perf_counter()
  try:
   a=SimpleNamespace(base=str(basep),transfer=str(sp),raw=str(rawp),metadata=str(metap),out=prefix+f'_program{k}',seconds=seconds,memory=cap,base_sha=sha(base),transfer_sha=sha(seed),post_lib='./libprovider_posterior.so',bins_lib='./libdirect_bins.so',direct_lib='./libdirect_provider.so')
   r=fit(a);stage={'program':k,'seed_sha':sha(seed),'allocated_seconds':seconds,'actual_seconds':perf_counter()-q0,'source_stage':r};stages.append(stage)
   chosen=r.get('refit')if r.get('selected')=='refit'else r.get('transfer')
   if chosen is not None:admit(Path(a.out+'.bin').read_bytes(),chosen['stats'],f'DGR program{k}')
   if 'unresolved' in r.get('status',''):unresolved.append(f'program{k} direct/relative refit incomplete')
   # Exact relative-only writer is distinct candidate, not assumption DGR dominates.
   wpath=Path(a.out+'_writer.bin');left=end-perf_counter()
   # Preserve remaining equal opportunity for unattempted program; source
   # relative score uses only remaining current branch allocation.
   left=min(left,seconds-(perf_counter()-q0))
   if wpath.is_file()and left>0:
    wp=wpath.read_bytes();_,d,pr=provider_read(wp);M=NativeProvider('./libdynamic_provider.so',base,cap,left)
    try:
     rr,_=M.run(raw,meta['offsets'],d,pr,left,code=wp);stage['relative_only']=report(rr,wp,base);admit(wp,rr,f'DPR program{k}')
    finally:M.close()
  except (Unresolved,MemoryError,ValueError)as ex:
   unresolved.append(f'program{k}: {type(ex).__name__} {ex}');save('resource or source offer unresolved')
 save('finite two generic copy-program source menu, unresolved offers explicitly retained' if unresolved else 'both finite generic copy programs source compared; no global rate/architecture optimum')
 print({'selected':best_name,'cp_bytes':len(best),'seconds':perf_counter()-t,'unresolved':unresolved},flush=True)
if __name__=='__main__':main()
