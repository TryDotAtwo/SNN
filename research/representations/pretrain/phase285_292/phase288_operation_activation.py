"""Actual complete source activation bound for learned structural operations."""
import json,pickle,hashlib,sys,time,resource
from pathlib import Path
from fractions import Fraction as F
from phase244_latent_key_geometry import load
from phase234_query_library import decode
from phase194_joint_local import read_local
from phase190_structural_direct import features
from raw_lexical_odds import read_frames
from predictive_state_operations import Work,ticks
from joint_latent_parse import Limits
from context_key_graph import Schema
from recurrent_raw_context import materialize
from recurrent_answer_trace import Tape,Chart
from recurrent_answer_fit import AnswerChart,fit_structure
from recurrent_answer_codec import wire,read
from weak_answer_witness import Replay
from recurrent_answer_model import Model
def setup(sec,records):
 t=time.perf_counter();base,bank,G,*_=load();w,old,source,T0=pickle.loads(Path('phase280_recurrent_event_tape.private.bin').read_bytes())
 o,s,b,patterns,reads=pickle.loads(Path('phase285_bound_motifs.private.bin').read_bytes());p,q,z,prices=pickle.loads(Path('phase287_operation_prices.private.bin').read_bytes());assert (o,s,b)==(p,q,z)==(old,source,w) and old==hashlib.sha256(base).hexdigest() and source==hashlib.sha256(Path('prontoqa_train_inputs.jsonl').read_bytes()).hexdigest()
 O=pickle.loads(Path('phase280_recurrent_offers.private.bin').read_bytes());S=Schema.read(w,G,bank);L=Limits(sys.maxsize,records,sec);W=Work(sys.maxsize,records,sec);K=materialize(S,patterns,());oldlaw,*_=decode(base);_,(G0,key,n0,rows,B)=read_local(oldlaw)
 return locals()
def run(sec,records):
 d=setup(sec,records);t=d['t'];base=d['base'];old=d['old'];source=d['source'];S=d['S'];L=d['L'];W=d['W'];K=d['K'];B=d['B'];G0=d['G0'];key=d['key'];n0=d['n0'];rows=d['rows'];patterns=d['patterns'];reads=d['reads'];O=d['O'];prices=d['prices'];bits=24;Z=1<<bits
 from collections import Counter
 from recurrent_activation_atlas import ActivationAtlas
 from joint_latent_parse import Refused
 from predictive_state_operations import Refused as WorkRefused
 T0=d['T0'];D=[];reason=None
 with Tape(S,L,W,source)as T:
  for i,V in enumerate(T0):T.add_events(V,i,source_verified=True)
  T.seal(len(T0))
  I,Y=read_frames('prontoqa_train_inputs.jsonl','prontoqa_train_answers.jsonl');assert len(I)==len(Y)==len(T.frames);By=[]
  for r,y in zip(I,Y):
   p=rows[int(features(G0,r['source'],r['query'],W).get(key,0)>n0)].prob(B.answers,y);By.append((p,p))
  with Chart(T,K,prior_only=False,checkpoints=False)as Q:
   R=Q.run(K,reads)
   with AnswerChart(R,B.answers,Y,By,bits,L,W,source,old,wire_model=wire) as C,ActivationAtlas(C) as A:
    for i,n in prices:
     try:
      M=materialize(S,patterns,(),offer=O[i]);r=A.screen(M,fee_floor=8*(n-len(base))*Z)
      D.append((i,n,r))
     except (Refused,WorkRefused,MemoryError) as e:reason=str(e);break
    masks=len(A.upper_cache);stats=dict(A.stats);baseU=A.base_upper/Z
    Path('phase288_operation_activation.private.bin').write_bytes(pickle.dumps((old,source,S.wire(),tuple(D)),protocol=5))
    P=[(i,n,r)for i,n,r in D if not r['excluded']];X=[(i,n,r)for i,n,r in D if r['excluded']]
    return dict(scope='all 647 actual single existing edit offers against same fixed 24 count readouts; perfect affected frames and free unchanged head bound, actual mandatory active CP; not new patterns or linked edits',frames=len(Y),offers=len(prices),screened=len(D),complete=len(D)==len(prices),excluded=len(X),open=len(P),by_kind=dict(Counter(O[i].kind for i,n,r in P)),fine=sum(r['fine']for i,n,r in D),distinct_masks=masks,base_raw_upper_bits=baseU,max_open_paid_bits=max((r['paid_upper']/Z for i,n,r in P),default=None),min_open_affected=min((r['affected']for i,n,r in P),default=None),max_open_affected=max((r['affected']for i,n,r in P),default=None),stats=stats,reason=reason,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase288_operation_activation.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
