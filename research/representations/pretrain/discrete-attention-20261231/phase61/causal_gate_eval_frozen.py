"""Frozen CIG/CIC/base/equal-code CTQ prospective evaluator. No fetch,
model selection or FIT. Caller supplies exact allowed raw/model digests,
external prefix length and output path after independent freeze approval.
"""
from pathlib import Path
from fractions import Fraction as F
from time import perf_counter
import json,hashlib,resource
from ctw_quant_eval_frozen import frozen_eval
from causal_gate_codec import unpack,Model
from causal_gate_native import Engine,log_interval,strict_sign
from ctw_mdl import Refuse

def checked(path,digest):
 w=Path(path).read_bytes()
 if hashlib.sha256(w).hexdigest()!=digest:raise ValueError('frozen checkpoint digest')
 return w

def eval_frozen(raw_path,raw_sha,n,base_path,base_sha,global_path,global_sha,context_path,context_sha,matched_path,matched_sha,out,seconds):
 t=perf_counter();end=t+seconds;B=checked(base_path,base_sha);G=unpack(checked(global_path,global_sha),B);M=unpack(checked(context_path,context_sha),B);X=checked(matched_path,matched_sha)
 if G.overrides():raise ValueError('global comparator is not global')
 if G.K and M.K and G.K!=M.K:raise ValueError('same K comparator')
 # Compare actual matched-cap candidate too; winner never refit.
 R=frozen_eval(raw_path,raw_sha,n,('CTQ1',base_path,base_sha),(('matched_CTQ',matched_path,matched_sha),),out+'_base');raw=Path(raw_path).read_bytes();ev=Path(R['events']).read_bytes();assert sha(raw)==raw_sha and sha(ev)==R['events_sha256'];K=G.K or M.K;P=R['base'];q=1<<P['tick_bits'];base=(F(P['raw_loss_ticks'][0],q),F(P['raw_loss_ticks'][1],q));L={};trans={};meta=None
 if K:
  G.K=M.K=K;memory=next(int(x.split()[1])*1024//2 for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:'));E=Engine('./libcausal_gated_copy.so',B,raw,ev,K,memory=max(0,memory-len(raw)-len(ev)),deadline=end,raw_sha=raw_sha,events_sha=R['events_sha256'])
  try:
   PG=E.score(G,deadline=end);PM=E.score(M,deadline=end);trans=dict(global_score=PG,context_score=PM,context_vs_global_strict_sign=strict_sign(PM,PG,len(M.wire())-len(G.wire())));meta=E.prep
  finally:E.close()
 else:PG=PM=dict(lo_m=1<<63,lo_e=-63,hi_m=1<<63,hi_e=-63)
 for name,C,P in (('global_CIC',G,PG),('context_CIG',M,PM)):
  a,b=log_interval(P);fee=8*(len(C.wire())-len(B));z=(base[0]-b,base[1]-a);L[name]=dict(bytes=len(C.wire()),raw_gain_vs_base=[str(a),str(b)],paid_gain_vs_base=[str(a-fee),str(b-fee)],raw_loss_bits=[str(v)for v in z],paid_loss_bits=[str(v+8*len(C.wire()))for v in z],overrides=len(C.overrides()),entries=len(C.entries),checkpoint_sha256=sha(C.wire()))
 a,b=log_interval(PG);c,d=log_interval(PM);fee=8*(len(M.wire())-len(G.wire()));gain=(c-b-fee,d-a-fee);match=R['arms']['matched_CTQ'];Q=1<<match['tick_bits'];m=(F(match['raw_loss_ticks'][0],Q)+8*len(X),F(match['raw_loss_ticks'][1],Q)+8*len(X));z=tuple(map(F,L['context_CIG']['paid_loss_bits']));R0=dict(scope='pre-frozen external-length raw heldout only, same base/K, no training, no throughput claim',raw_sha256=raw_sha,raw_bytes=n,base=R,global_context=L,context_paid_gain_vs_global=[str(v)for v in gain],context_paid_gain_vs_matched_CTQ=[str(m[0]-z[1]),str(m[1]-z[0])],native=trans,native_prep=meta,total_seconds=perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 with open(out+'.json','x')as f:json.dump(R0,f,sort_keys=True);return R0

def sha(x):return hashlib.sha256(x).hexdigest()
