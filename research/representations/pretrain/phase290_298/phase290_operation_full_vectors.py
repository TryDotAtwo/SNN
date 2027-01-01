"""Actual exact source vectors on Atlas-open single structural edits.
Complete paid Jensen bound before any source head fitting. Persist only
private offer-specific receipts so interruption resumes without replay.
"""
import sys,json,pickle,time,resource,hashlib
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
from phase288_operation_activation import setup
from phase190_structural_direct import features
from raw_lexical_odds import read_frames
from predictive_state_operations import ticks,Refused as WorkRefused
from joint_latent_parse import Refused
from recurrent_raw_context import materialize
from recurrent_answer_trace import Tape,Chart
from recurrent_answer_fit import AnswerChart
from recurrent_answer_codec import wire
def run(sec,records,backend):
 d=setup(sec,records);t=d['t'];base=d['base'];old=d['old'];source=d['source'];w=d['w'];S=d['S'];L=d['L'];W=d['W'];K=d['K'];B=d['B'];G0=d['G0'];key=d['key'];n0=d['n0'];rows=d['rows'];patterns=d['patterns'];reads=d['reads'];O=d['O'];bits=24;Z=1<<bits
 a,b,c,atlas=pickle.loads(Path('phase288_operation_activation.private.bin').read_bytes());assert (a,b,c)==(old,source,w)
 todo=sorted(((i,n,r)for i,n,r in atlas if not r['excluded']),key=lambda a:(-a[2]['paid_upper'],a[1],a[0]));receipt=Path('phase290_operation_vectors.private.bin');D={}
 identity=tuple((p,hashlib.sha256(Path(p).read_bytes()).hexdigest())for p in ('phase280_recurrent_offers.private.bin','phase285_bound_motifs.private.bin','phase288_operation_activation.private.bin'))
 meta=receipt.with_suffix('.identity')
 if meta.exists():assert pickle.loads(meta.read_bytes())==identity
 else:meta.write_bytes(pickle.dumps(identity,protocol=5))
 if receipt.exists():
  a,b,c,D=pickle.loads(receipt.read_bytes());assert (a,b,c)==(old,source,w)
  J={i:n for i,n,r in todo};assert set(D)<=set(J) and all(D[i][0]==J[i]for i in D)
 reason=None
 if backend=='shared':
  from pgm_shared_observer import SharedChart
  CK=SharedChart
 else:CK=Chart
 with Tape(S,L,W,source)as T:
  for i,V in enumerate(d['T0']):T.add_events(V,i,source_verified=True)
  T.seal(len(d['T0']));I,Y=read_frames('prontoqa_train_inputs.jsonl','prontoqa_train_answers.jsonl');assert len(I)==len(Y)==len(T.frames);By=[]
  for r,y in zip(I,Y):
   p=rows[int(features(G0,r['source'],r['query'],W).get(key,0)>n0)].prob(B.answers,y);By.append((p,p))
  with CK(T,K,prior_only=False,checkpoints=False) as C0:
   for i,n,u in todo:
    if i in D:continue
    try:
     L.charge(1);M=materialize(S,patterns,(),offer=O[i]);R=C0.run(M,reads)
     with AnswerChart(R,B.answers,Y,By,bits,L,W,source,old,wire_model=wire) as C:
      raw=C.full_upper();fee=8*(n-len(base))*Z;paid=raw-fee
      D[i]=(n,raw,paid,R.stats)
      if paid>0:print('OPEN',i,O[i].kind,'paid_upper',paid/Z,flush=True)
    except (Refused,WorkRefused,MemoryError) as e:reason=str(e)or type(e).__name__;break
    # One private source-evaluation receipt; no periodic raw snapshots.
    tmp=receipt.with_suffix('.tmp');tmp.write_bytes(pickle.dumps((old,source,w,D),protocol=5));tmp.replace(receipt)
    if len(D)%10==0:print('vectors',len(D),'/',len(todo),flush=True)
 P=[(i,n,r,p)for i,(n,r,p,s)in D.items() if p>0]
 return dict(scope='actual exact all-frame same 24 observer vectors for Atlas-open single structural edits; free proper head fee lower, no fit yet; not all architecture',atlas_open=len(todo),screened=len(D),complete=set(D)=={i for i,n,r in todo},excluded=len(D)-len(P),open=len(P),open_kinds=dict(Counter(O[i].kind for i,n,r,p in P)),max_open_paid_bits=max((p/Z for i,n,r,p in P),default=None),reason=reason,backend=backend,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]),sys.argv[3]);Path('phase290_operation_full_vectors.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
