"""Actual input-only projected virtual relation catalog and physical match-readout price."""
import pickle,json,sys,time,hashlib,resource
from pathlib import Path
from collections import Counter
from phase244_latent_key_geometry import load
from context_key_graph import Schema
from projected_virtual_relations import acquire
from recurrent_raw_context import MemoryKeys
from recurrent_answer_model import Model,Readout
from recurrent_answer_codec import wire,read
from joint_latent_parse import Limits,Refused
def build(S,o):
 C=o.construct(S);P=o.match_pattern(S,C.virtual_route);K=MemoryKeys(S,C.program(S,(P,)),tuple(range(len(S.routes))),());return K,(Readout(0),)
def run(sec,records):
 t=time.perf_counter();base,bank,G,*_=load();w,old,source,T=pickle.loads(Path('phase280_recurrent_event_tape.private.bin').read_bytes());assert old==hashlib.sha256(base).hexdigest()and source==hashlib.sha256(Path('prontoqa_train_inputs.jsonl').read_bytes()).hexdigest()
 S=Schema.read(w,G,bank);L=Limits(sys.maxsize,records,sec);cap=json.load(open('phase282_recurrent_answer_append.json'))['max_full_cp_bytes']
 with acquire(S,T,L,records) as C:
  def price(o):
   K,A=build(S,o);return len(wire(Model(base,K,A)))
  R=C.offers(max_records=records,physical_cap=cap,price=price)
  O=R.pop('offers');V=Counter(o.arity for o,n in O)
  Path('phase291_virtual_relations.private.bin').write_bytes(pickle.dumps((old,source,w,O),protocol=5))
  check=None
  if O:
   o,n=O[0];K,A=build(S,o);p0=wire(Model(base,K,A));m=read(p0);assert m.K.program.spec==K.program.spec and wire(m)==p0;check=dict(bytes=len(p0),magic=p0[:4].decode(),virtual_routes=len(m.K.program.spec.ports)-len(S.routes))
  return dict(scope='actual prior TRAIN adjacent linked inverse projection witnesses, positive-support nonempty target projection + origin mappings, exact physical JRA3 candidate with one derived/observed match readout, not all virtual patterns',frames=len(T),**R,admitted=len(O),arity=dict(V),cp_range=[min(n for o,n in O),max(n for o,n in O)]if O else None,one_portable_codec=check,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase291_virtual_relations_acquire.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
