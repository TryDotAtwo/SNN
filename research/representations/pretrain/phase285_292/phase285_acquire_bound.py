"""Input-only actual Phase280 recurrent bound motif catalog."""
import sys,json,pickle,hashlib,time,resource
from pathlib import Path
from phase244_latent_key_geometry import load
from context_key_graph import Schema
from recurrent_answer_trace import Tape
from recurrent_bound_motifs import acquire,materialized
from recurrent_answer_model import Model
from recurrent_answer_codec import wire
from recurrent_raw_context import materialize
from joint_latent_parse import Limits
from predictive_state_operations import Work
def run(sec,records):
 t=time.perf_counter();base,bank,G,*_=load();w,old,source,T0=pickle.loads(Path('phase280_recurrent_event_tape.private.bin').read_bytes());o,s,b,p=pickle.loads(Path('phase281_recurrent_patterns.private.bin').read_bytes());assert (o,s,b)==(old,source,w) and old==hashlib.sha256(base).hexdigest() and source==hashlib.sha256(Path('prontoqa_train_inputs.jsonl').read_bytes()).hexdigest()
 S=Schema.read(w,G,bank);L=Limits(sys.maxsize,records,sec);W=Work(sys.maxsize,records,sec);cap=json.load(open('phase282_recurrent_answer_append.json'))['max_full_cp_bytes'];neutral=len(wire(Model(base,materialize(S,(),()),())))
 with Tape(S,L,W,source) as T:
  for i,V in enumerate(T0):T.add_events(V,i,source_verified=True)
  T.seal(len(T0));O,H=acquire(T,cap-neutral,records,seed_patterns=p);Q=[]
  for r in O:
   k,a=materialized(S,(r,));n=len(wire(Model(base,k,a)))
   if n<=cap:Q.append(r)
  k,a=materialized(S,Q,unbound=p)
  Path('phase285_bound_motifs.private.bin').write_bytes(pickle.dumps((old,source,w,k.program.patterns,a),protocol=5))
  return dict(scope='actual TRAIN input-only source/query bound connected short-path proposal, no target; no all-pattern claim',receipt=H,physical_admitted=len(Q),unbound=len(p),patterns=len(k.program.patterns),reads=len(a),physical_cap=cap,neutral=neutral,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase285_acquire_bound.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
