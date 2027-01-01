"""Input-only completed-source causal virtual donor query acquisition.
Actual observed TRAIN query may propose provider structures, never deployment.
"""
import pickle,json,sys,time,hashlib,base64,resource
from pathlib import Path
from phase244_latent_key_geometry import load
from context_key_graph import Schema
from recurrent_answer_trace import Tape
from virtual_query_donors import acquire,geometry,source_substitutions,Model
from joint_latent_parse import Limits
from predictive_state_operations import Work
def run(sec,records):
 t=time.perf_counter();base,bank,G,D,*_=load();w,old,source,T0=pickle.loads(Path('phase280_recurrent_event_tape.private.bin').read_bytes());i=Path('prontoqa_train_inputs.jsonl');assert old==hashlib.sha256(base).hexdigest()and source==hashlib.sha256(i.read_bytes()).hexdigest()
 X=tuple((base64.b64decode(r['source'],validate=True),base64.b64decode(r['query'],validate=True))for r in map(json.loads,i.open()));assert len(X)==len(T0)
 S=Schema.read(w,G,bank);L=Limits(sys.maxsize,records,sec);W=Work(sys.maxsize,records,sec)
 with Tape(S,L,W,source)as T:
  for k,V in enumerate(T0):T.add_events(V,k,source_verified=True)
  T.seal(len(T0))
  with acquire(T,records)as C:
   H=C.offers(max_records=records);O=tuple(o for o,n in H.pop('offers'))
  R=geometry(T,O)
  # Actual source/query projection hit is only proposal geometry.
  active=[sum(r[j][0]>0 for r in R.rows)for j,o in enumerate(O)];hits=[sum(r[j][2]>0 for r in R.rows)for j,o in enumerate(O)]
  A=source_substitutions(T,O,D,((f.token,X[k][1])for k,f in enumerate(T.frames)),records=records)
  B=A.pop('offers');P=tuple((x,n,len(Model(base,x,1,1).wire(G)))for x,n in B)
  Path('phase296_virtual_query_offers.private.bin').write_bytes(pickle.dumps((old,source,w,O,P),protocol=5))
  return dict(scope='actual TRAIN completed source virtual birth from chronological linked source pairs only, observed query proposals for existing renderer variables, no answer targets; geometry not likelihood',projection_menu=H,projections=len(O),geometry_complete=R.complete,geometry_receipt=R.receipt,geometry_reason=R.reason,max_active_frames=max(active,default=0),max_projection_hit_frames=max(hits,default=0),substitutions=A,actual_distinct_donors=len(P),cp_range=[min(n for x,s,n in P),max(n for x,s,n in P)]if P else None,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase296_virtual_query_acquire.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
