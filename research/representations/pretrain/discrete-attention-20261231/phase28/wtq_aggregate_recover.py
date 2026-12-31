"""Recover one frozen diagnostic output lost to NumPy integer JSON serialization.
No fitting, no model selection, same frozen checkpoints, same fixed metric.
"""
import json,time,hashlib
from pathlib import Path
import numpy as np
from wtq_grouped_attention import Base
from wtq_aggregate import AData,AProg,metrics,wire
from wtq_aggregate_preflight import split
if __name__=='__main__':
 t=time.perf_counter();R=json.loads(Path('wtq_aggregate_freeze.json').read_text());D,V=split();B=Base(D);assert B.wire()==Path('wtq_aggregate_base.bin').read_bytes();heads=R['heads'];C=AData(V,B,True);Q=AProg(C,heads)
 for a in R['arms']:
  progs=[((u[0],)+tuple(tuple(r)for r in u[1:]),e)for u,e in a['programs']];k=np.array(a['k'],np.int32);F=[tuple(x)for x in a['features']];assert wire(heads,progs,k,F)==Path('wtq_aggregate_'+a['name']+'.bin').read_bytes();a['conditional']=metrics(C,B,Q,progs,k,F,True);a['conditional']['counts']={x:int(y)for x,y in a['conditional']['counts'].items()};print('FROZEN_RECOVERY',a['name'],a['conditional'],flush=True)
 out=dict(freeze=R,conditional=C.meta,conditional_union=int(C.rawsupport.sum()),recovery_seconds=time.perf_counter()-t,scope='one recovery of previously attempted frozen conditional after serialization error; no refit or model change; original outcome not available',seconds=R['fit_seconds']+time.perf_counter()-t);Path('wtq_aggregate_result.json').write_text(json.dumps(out,indent=2));print('COMPLETE',flush=True)
