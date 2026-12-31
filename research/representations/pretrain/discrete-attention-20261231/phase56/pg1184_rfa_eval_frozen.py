"""One-shot frozen RFA evaluation on the fixed heldout CTE1 panel; no fitting."""
import json,hashlib,resource
from pathlib import Path
from time import perf_counter
from residual_raw import Native,BaseLedger,Ledger,unpack,pack
start=perf_counter();freeze=json.loads(Path('pg1184_frozen_panel.json').read_text());m=json.loads(Path('pg1184_holdout_metadata.json').read_text());v=json.loads(Path('pg1184_holdout_eval.json').read_text())
raw=Path('pg1184_holdout.raw').read_bytes();sha=lambda x:hashlib.sha256(x).hexdigest()
assert sha(raw)==m['sha256']==v['input_sha256'] and len(raw)==freeze['heldout_bytes']==m['bytes'] and m['sha256']!=freeze['fit_sha256']
B=Path('pg1184_ctp.bin').read_bytes();D={x['name']:x for x in freeze['models']}
assert sha(B)==D['base']['sha256'] and len(B)==D['base']['bytes']
L0=BaseLedger.cte1(v['events'],B,len(raw),m['sha256']);assert L0.context_cap==v['contexts']
N=Native('./libresidual_raw.so')
avail=int(next(l.split()[1]for l in Path('/proc/meminfo').read_text().splitlines()if l.startswith('MemAvailable:')))*1024;mem=avail//2-L0.bytes-len(raw)
assert mem>0
# Table width criterion is numerical only, not learned model selection.
L=Ledger(N,raw,(0,len(raw)),L0,freeze['head_cap_bytes'],float('inf'),mem)
R={}
for name in ('static','recurrent'):
 t=perf_counter();z=Path(D[name]['path']).read_bytes();assert sha(z)==D[name]['sha256'] and len(z)==D[name]['bytes'] and z.startswith(B)
 h=z[len(B):];q=unpack(h);assert pack(q)==h
 assert 16*len(raw)*(q.K+1)+L.table.array.nbytes<=mem
 l,u=L.score(q);fee=8*len(h)*L.Q
 R[name]=dict(full_bytes=len(z),module_bytes=len(h),raw_gain_ticks=[l+fee,u+fee],paid_gain_ticks=[l,u],tick_bits=L.table.T.r,raw_gain_interval_bits=[(l+fee)/L.Q,(u+fee)/L.Q],paid_gain_interval_bits=[l/L.Q,u/L.Q],seconds=perf_counter()-t,sha256=sha(z),states=q.K)
R.update(scope='single frozen external-length heldout, no fit; same primary CTP ledger',input_sha256=m['sha256'],input_bytes=len(raw),ledger_sha256=v['events_sha256'],table_h=L.table.T.h,score_precision=L.table.T.r,total_seconds=perf_counter()-start,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
with open('pg1184_rfa_holdout.json','x')as f:json.dump(R,f,indent=2)
print(json.dumps(R))
