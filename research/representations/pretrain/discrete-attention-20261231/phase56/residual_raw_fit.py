"""One authorized FIT-only RFA1 matched-arm run; no heldout access.
CLI: python -B residual_raw_fit.py RAW META LIB OUTPUT_PREFIX SECONDS MEMORY_BYTES
Parent controls invocation and immutable CTP1 metadata; no fetch.
"""
from residual_raw import *
from pathlib import Path
import hashlib,json,resource,sys,time
def sha(x):return hashlib.sha256(x).hexdigest()
def run(raw_path,meta_path,lib,out_prefix,seconds,memory):
 start=perf_counter();deadline=start+seconds;cap=299
 meta=json.loads(Path(meta_path).read_text());N=int(meta['fit_bytes']);B=Path(meta['checkpoint']).read_bytes()
 if not B.startswith(b'CTP1')or sha(B)!=meta['checkpoint_sha256']or len(B)!=meta['checkpoint_bytes']or not meta['exact_replay_factor_bag']:raise ValueError('final reduced base required')
 bound=min(1200.,float(meta['times']['total'])+float(meta['times'].get('old_sunk',0.)))
 if not 0<seconds<=bound:raise ValueError('full baseline-derived time cap')
 raw=Path(raw_path).read_bytes()
 if len(raw)!=N or sha(raw)!=meta['fit_sha256'] or meta['raw_bits']!=8*N:raise ValueError('same frozen FIT')
 # Continuous one document with no artificial framing, exact checkpoint+raw manifest
 base=BaseLedger.cte1(meta['events'],B,N,meta['fit_sha256'])
 if base.context_cap!=meta['contexts']:raise ValueError('ledger context manifest')
 native=Native(lib);mem0=memory-base.bytes-N
 if mem0<=0:raise RuntimeError('base ledger memory cap')
 L=Ledger(native,raw,(0,N),base,cap,max(0.,deadline-perf_counter()),mem0);prep=perf_counter()-start
 R=dict(scope='same official PG1184 FIT only; frozen CTP1 exact observed ledger, one continuous document; no reserve read',raw_bytes=N,fit_sha256=meta['fit_sha256'],base_sha256=sha(B),base_bytes=len(B),extension_cap_bytes=cap,whole_cap_bytes=len(B)+cap,total_seconds_cap=seconds,baseline_time_bound=bound,logical_memory_cap=memory,base_ledger_bytes=base.bytes,table=dict(h=L.table.T.h,r=L.table.T.r,u=L.table.T.u,table_bytes=int(L.table.array.nbytes),all_gain_width_upper_bits=16*N*L.table.width/L.Q),preparation_seconds=prep)
 def finish(status):
  R.update(status=status,total_seconds=perf_counter()-start,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
  with open(out_prefix+'.json','x')as f:json.dump(R,f,sort_keys=True)
  return R
 # Shared strong phase-only K1 incumbent, one actual fit/price (not repeated per arm).
 t=perf_counter();initial=fit_head(L,make(1),cap,deadline);T1=perf_counter()-t
 R['common_head_seconds']=T1
 if initial is None:return finish('unresolved common head budget')
 R['common_head']=model_summary(initial,L.Q)
 # Reserve measured empirical allowance of two K1 costs per each K2 head,
 # not a proven runtime bound. If that leaves no room, no partial fit rescue.
 rem=deadline-perf_counter()-4*T1
 if rem<=0:return finish('unresolved preflight budget; no seed scan')
 seeds,stats=L.seed(rem,mem0-L.table.array.nbytes);R['seed']=stats
 if seeds is None or stats['status']!='complete':return finish('unresolved incomplete seed; no fit')
 sig={0:[0,0],1:[0,0]}
 for s in seeds:
  sig[s.mode][0]+=1
  if (int(s.upper_bits)-8*(10+2*int(s.nops)))*L.Q>initial[0]:sig[s.mode][1]+=1
 R['seed_offer_counts']={'recurrent':{'nondegenerate':sig[0][0],'upper_can_beat_shared_head':sig[0][1]},'static':{'nondegenerate':sig[1][0],'upper_can_beat_shared_head':sig[1][1]}}
 if not sig[0][1]:return finish('certified one/two-trigger recurrent seed exclusion vs shared head, no larger-family claim')
 arm=max(0.,(deadline-perf_counter())/2);R['equal_marginal_arm_seconds_cap']=arm
 fit_mem=mem0-L.table.array.nbytes-int(stats['required_records'])*C.sizeof(Seed)
 R['remaining_logical_fit_payload']=fit_mem
 if fit_mem<84*N:return finish('unresolved declared head payload memory; no fit')
 if arm<T1:return finish('unresolved insufficient full candidate budget')
 # Identical remaining maximum wall budget, same exact base, code and common prep;
 # unused budget not transferred between arms. Actual wall may differ.
 t=perf_counter();S,s=seed_fit(L,seeds,cap,t+arm,fit_mem,1,initial);R['static']=dict(summary=model_summary(S,L.Q),fit=s)
 t=perf_counter();M,z=seed_fit(L,seeds,cap,min(t+arm,deadline),fit_mem,0,initial);R['recurrent']=dict(summary=model_summary(M,L.Q),fit=z)
 R['paired_paid_gain_over_static_bits_interval']=[(M[0]-S[1])/L.Q,(M[1]-S[0])/L.Q]
 # Unit exact integer acceptance; float reporting not decision.
 qualified=M[0]>0 and M[0]>S[1] and M[3].K>1
 R['qualifies_for_separate_frozen_panel']=qualified
 R['base_paid_optimum_context_reinvestment_fit_bound']='Any reachable same-menu CTP1 +E code raw gain<=8E (global exact base paid optimum); actual expanded freeze still required before any prospective score.'
 # Joint base+extension self-delimiting; actual byte count includes all.
 for name,m in [('static',S),('recurrent',M)]:
  x=B+m[2];dest=out_prefix+'.'+name+'.bin'
  with open(dest,'xb')as f:f.write(x)
  R[name]['full_checkpoint']=dest;R[name]['full_bytes']=len(x);R[name]['sha256']=sha(x);R[name]['module_bytes']=len(m[2])
 return finish('FIT paid recurrent qualified'if qualified else 'FIT recurrence/menu negative or unresolved vs strong static; no reserve')
if __name__=='__main__':
 x=run(*sys.argv[1:5],float(sys.argv[5]),int(sys.argv[6]));print(json.dumps(x,sort_keys=True))
