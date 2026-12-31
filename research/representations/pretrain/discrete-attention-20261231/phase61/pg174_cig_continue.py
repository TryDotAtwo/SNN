"""Authorized incremental FIT-only completion after measured resource
refusal. Same frozen raw/ledger/base/global CP, no network/base/global
refit/heldout. Exact cheap joint gate continuation and pending save.
"""
import time,resource,hashlib,json,sys
from pathlib import Path
T=time.perf_counter();CAP=52.656596776003425;END=T+CAP;P='pg174_cig'

def sha(x):return hashlib.sha256(x).hexdigest()
def memhalf():return next(int(x.split()[1])*1024//2 for x in open('/proc/meminfo')if x.startswith('MemAvailable:'))
m=memhalf();h=resource.getrlimit(resource.RLIMIT_AS)[1];m=min(m,h)if h!=resource.RLIM_INFINITY else m;resource.setrlimit(resource.RLIMIT_AS,(m,m))
from ctw_mdl import Refuse
from causal_gate_codec import unpack
from causal_gate_native import Engine
from causal_gate_fast import complete
for x in ('_incremental_result.json','_incremental_context.bin','_incremental_global.bin','_incremental_pending.bin'):
 if Path(P+x).exists():raise FileExistsError(P+x)
RR=Path(P+'_result.json').read_bytes();assert sha(RR)=='1e111b1378516b8e8e844edf4b7b859d6b89f83e1e96332ac56f839c063a1bf9';R=json.loads(RR);B=Path(P+'_ctq.bin').read_bytes();G=Path(P+'_global.bin').read_bytes();X=Path(P+'_fit.raw').read_bytes();V=Path(P+'_ctq.events').read_bytes();assert sha(B)==R['ctq']['checkpoint_sha256']=='a59a100d06d8a35ad061314c2929f742ce16d4060c90ce362e3a8e358788f0b9'and sha(G)==R['global_sha256']=='4ac331497e3b620cfc9b775cc98702e40e75636e12c9479bbd98e05ef2e3c75a'and sha(X)==R['manifest']['fit_sha256']and sha(V)==R['ctq']['events_sha256']
assert Path(P+'_context.bin').read_bytes()==G and R['context']['work']['exact_chart_scores']==2 and not any(x.get('accepted')for x in R['context']['history'])
M=unpack(G,B);score0=R['context']['final_native_score'];K=M.K;old=R['seconds'];reserve=max(R['global_refine']['measured_full_score_reserve_seconds'],R['context']['measured_full_score_reserve_seconds']);E=None
meta=dict(scope='incremental decision-changing completion only after initial exact context score refusal; same FIT/base/global/K, no heldout',initial_total_seconds=old,incremental_soft_seconds_cap=CAP,planned_full_total_soft_seconds=R['total_soft_seconds_cap']+CAP,hard_AS_bytes=m,fit_sha256=sha(X),base_sha256=sha(B),initial_global_sha256=sha(G),events_sha256=sha(V),K=K,prior_completed_full_score_wall_reserve=reserve,prior_native_posterior_seconds=R['global_refine']['history'][-1]['proposal']['posterior']['seconds'])
def sink(X,kind,info):
 # Every attempted candidate is saved before exact score; pending is
 # NEVER a selected checkpoint until strict full score acceptance.
 p=Path(P+'_incremental_pending.bin');q=p.with_suffix('.tmp');q.write_bytes(X.wire());q.replace(p)
 Path(P+'_incremental_pending.json').write_text(json.dumps(dict(sha=sha(X.wire()),bytes=len(X.wire()),kind=kind,scope='unaccepted pending actual candidate, not for heldout'),sort_keys=True))
try:
 E=Engine('./libcausal_gated_copy.so',B,X,V,K,memory=max(0,memhalf()-len(X)-len(V)),deadline=END,raw_sha=R['manifest']['fit_sha256'],events_sha=R['ctq']['events_sha256']);states=R['context_resource']['occupancy_state_cap'];C,G1,L=complete(E,M,score0,max(0,END-time.perf_counter()),score_reserve=reserve,state_cap=states,pending_sink=sink);meta['fit']=L
except Refuse as ex:C=G1=M;meta.update(status='unresolved native resource',detail=str(ex))
finally:
 if E is not None:E.close()
for suffix,cp in (('_incremental_context.bin',C),('_incremental_global.bin',G1)):
 with open(P+suffix,'xb')as f:f.write(cp.wire())
meta.update(context_bytes=len(C.wire()),global_bytes=len(G1.wire()),context_sha256=sha(C.wire()),global_sha256=sha(G1.wire()),additional_seconds=time.perf_counter()-T,full_combined_seconds=old+time.perf_counter()-T,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
with open(P+'_incremental_result.json','x')as f:json.dump(meta,f,sort_keys=True)
print(json.dumps({k:v for k,v in meta.items()if k!='fit'}))
