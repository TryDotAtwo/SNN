"""Frozen one-use input-only transfer score. No rate/tokenizer/role fit.
Same frozen initial predictors, causal raw after-field adaptation only.
"""
import json,base64,time,sys,resource,hashlib,subprocess
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
from role_capture_ppm import Packet,Adaptive
from role_capture_prefix import prefix_fields
from phase194_joint_local import read_jml
from phase182_joint_role import read_jmr
from phase187_local_gate import bounds
from phase168_field_mixture import score
from big_factor_log_intervals import bounded
from predictive_state_operations import Work,Refused
from raw_lexical_odds import get
r=json.load(open('phase195_input_transfer_freeze.json'));assert not Path('phase195_input_transfer_result.json').exists()
for p,v in r['models'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==v['sha256']and Path(p).stat().st_size==v['bytes']
I=tuple((base64.b64decode(q['source'],validate=True),base64.b64decode(q['query'],validate=True))for q in map(json.loads,open('phase195_transfer_inputs.private.jsonl')));P,a,M=read_jml(Path('phase192_structured_local_local.private.bin').read_bytes());P0,b,N=read_jmr(Path('phase181_role_capture.private.bin').read_bytes());assert P==P0 and M.initial_wire()==N.initial_wire();pp=Path('phase195_transfer_ppm_byte.private.bin').read_bytes();Q=Packet(I,P,pp,trusted=True);t=time.perf_counter();W=Work(sys.maxsize,2000000,240);out={}
try:
 with open('phase195_transfer_RLI1.private.bin','wb')as f:_,Z,E=prefix_fields(Q,M.initial_wire(),W,2000000,sink=f.write)
 e={k:v for k,v in E.items()if k not in ('binding','grammar_cp_sha256','RLI1_sha256')};out['ledger']=e
 if E['complete']:
  path='phase195_transfer_RLI1.private.bin';assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==E['RLI1_sha256'];cpL=Path('phase192_structured_local_local.private.bin').read_bytes();cpF=Path('phase181_role_capture.private.bin').read_bytes();lo,hi=bounds(json.loads(subprocess.check_output(['./phase187_local_rate',path,'score',str(a[0]),str(a[1])],text=True)));fee=8*(len(cpL)-len(P));lf,hf=score(Z,b[0],b[1],0),score(Z,b[0],b[1],0,True);ff=8*(len(cpF)-len(P));X=Counter()
  for j,(q,v)in enumerate(Q.lengths):
   n=sum(len(x[j])for x in I);X[q+v]+=len(I)+n;X[q]-=len(I)
   if n:X[v]-=n
  g,h,_=bounded(X.items(),F(1,128));u,v=bounds(json.load(open('phase195_transfer_ppm_byte.log')));base=(g+u,h+v);out.update(scope='frozen prospective INPUT-ONLY transfer, no fitting, no answer, no future reuse',frames=len(I),bytes=Q.N,PPM_NLL=list(map(float,base)),local_raw_gain=[float(lo),float(hi)],local_paid_gain=[float(lo-fee),float(hi-fee)],field_raw_gain=[float(lf),float(hf)],field_paid_gain=[float(lf-ff),float(hf-ff)],local_minus_field_paid=[float(lo-fee-(hf-ff)),float(hi-fee-(lf-ff))],initial_CP_bytes={'PPM':len(P),'local':len(cpL),'field':len(cpF)})
except (Refused,MemoryError,RecursionError)as e:out.update(status='resource_partial',reason=str(e))
Q.close();out['seconds']=time.perf_counter()-t;out['peak_RSS_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;Path('phase195_input_transfer_result.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
