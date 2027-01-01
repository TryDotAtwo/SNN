"""Actual source-only physical code screen of all offered structural operations."""
import pickle,json,hashlib,time,sys
from pathlib import Path
from collections import Counter
from phase244_latent_key_geometry import load
from context_key_graph import Schema
from recurrent_raw_context import materialize
from recurrent_answer_model import Model
from recurrent_answer_codec import wire
from joint_latent_parse import Limits,Refused
def run(sec,records):
 t=time.perf_counter();base,bank,G,*_=load();w,old,source,T0=pickle.loads(Path('phase280_recurrent_event_tape.private.bin').read_bytes());O=pickle.loads(Path('phase280_recurrent_offers.private.bin').read_bytes());assert old==hashlib.sha256(base).hexdigest() and source==hashlib.sha256(Path('prontoqa_train_inputs.jsonl').read_bytes()).hexdigest()
 S=Schema.read(w,G,bank);L=Limits(sys.maxsize,records,sec);cap=json.load(open('phase282_recurrent_answer_append.json'))['max_full_cp_bytes'];D=[];reason=None;N=Counter()
 for i,o in enumerate(O):
  try:
   L.charge(1);K=materialize(S,(),(),offer=o);n=len(wire(Model(base,K,())))
   if n<=cap:D.append((i,n));N[o.kind]+=1
  except (Refused,MemoryError) as e:reason=str(e);break
 Path('phase287_operation_prices.private.bin').write_bytes(pickle.dumps((old,source,w,tuple(D)),protocol=5))
 return dict(scope='exact minimum active JRA2 physical bytes for each existing single offered edit, no readout fee; does not exclude linked edits or other codecs',offers=len(O),admitted=len(D),excluded=len(O)-len(D)if reason is None else None,by_kind=dict(N),complete=reason is None,reason=reason,cp_range=[min(n for i,n in D),max(n for i,n in D)]if D else None,seconds=time.perf_counter()-t)
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase287_operation_prices.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
