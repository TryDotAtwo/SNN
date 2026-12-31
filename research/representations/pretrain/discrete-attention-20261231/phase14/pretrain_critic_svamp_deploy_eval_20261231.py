"""Single authorized fresh SVAMP numeric direct-answer run."""
import json,hashlib,time,resource
from pathlib import Path
from gsm_question_route import Planner
from pretrain_critic_svamp_eval_20261231 import run,read_svamp
from pretrain_critic_gsm8k_eval_20261231 import read_jsonl,raw_digest
from pretrain_critic_qplan_slices_20261231 import MODES
def sha(b):return hashlib.sha256(b).hexdigest()
t=time.perf_counter();wire=Path('gsm_qplan.bin').read_bytes()
assert sha(wire)=='ffbf09fb797c2f956514e821f505344ec6aa25ffcf86b0101e60a2b999fd15d8'
M=Planner.unpack(wire);train=read_jsonl('gsm8k_train.jsonl')
assert raw_digest(train)=='182ebeaf47d111f57c1768d0feb4b8837126a735c5d8c53cadbe481cee99cbc4'
source={f:sha(Path(f).read_bytes()) for f in ('gsm_question_plan.py','gsm_question_route.py','gsm_raw_arithmetic.py','critic_svamp_eval/pretrain_critic_svamp_eval_20261231.py','critic_svamp_eval/qplan_frozen_eval.py')}
data=Path('critic_svamp_eval/SVAMP.json').read_bytes()
assert sha(data)=='5be77703a6d891ae476d7c082787ad361392aa02453b132516cdd5f4e7934e3e'
rows=read_svamp(data);prep=time.perf_counter()-t
cache={}
def predict(q,m):
    if q not in cache:cache[q]=M.predict(q)
    return cache[q][m]
models={m:(lambda q,m=m:predict(q,m)) for m in MODES}
res=run(rows,train,models,body_diagnostic=True)
res.update(test_sha=sha(data),qp1_sha=sha(wire),original_cp_bytes=len(wire),source_sha=source,prep_seconds=prep,wall_seconds=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,shared_prediction_queries=len(cache),timing_scope='one shared nine-arm frozen predictor result per distinct raw prompt; per-arm aggregate times not standalone')
with open('critic_svamp_eval/result.json','w') as f:json.dump(res,f,sort_keys=True,indent=2)
print(json.dumps({'n':res['n'],'wall':res['wall_seconds'],'peak_rss_kib':res['peak_rss_kib'],'shared_prediction_queries':len(cache),'arms':{k:v['strata']['all'] for k,v in res['arms'].items()}},sort_keys=True))
