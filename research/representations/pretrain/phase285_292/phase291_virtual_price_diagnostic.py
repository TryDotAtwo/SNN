"""Reproducible JRA3 physical full/neutral price geometry and portable codec.
No answer labels. Actual source owner same Phase280 tape.
"""
import pickle,json,hashlib,sys,time
from pathlib import Path
from collections import Counter
from phase244_latent_key_geometry import load
from context_key_graph import Schema
from projected_virtual_relations import acquire
from recurrent_answer_model import Model
from recurrent_answer_codec import wire,read,program_body
from phase291_virtual_relations_acquire import build
from joint_latent_parse import Limits
def run(sec,records):
 base,bank,G,*_=load();w,old,src,T=pickle.loads(Path('phase280_recurrent_event_tape.private.bin').read_bytes());assert old==hashlib.sha256(base).hexdigest()and src==hashlib.sha256(Path('prontoqa_train_inputs.jsonl').read_bytes()).hexdigest();S=Schema.read(w,G,bank);L=Limits(sys.maxsize,records,sec);cap=json.load(open('phase282_recurrent_answer_append.json'))['max_full_cp_bytes']
 with acquire(S,T,L,records) as C:
  R=C.offers(max_records=records);O=R.pop('offers');P=[]
  for o,_ in O:
   K,A=build(S,o);p=wire(Model(base,K,A));n=wire(Model(base,K,()));P.append((o,len(p),len(n)))
  o,f,n=min(P,key=lambda x:x[1]);K,A=build(S,o);p=wire(Model(base,K,A));m=read(p);assert wire(m)==p and m.K.program.spec==K.program.spec
  Path('phase291_virtual_price_diagnostic.private.bin').write_bytes(pickle.dumps((old,src,w,tuple(P)),protocol=5))
  return dict(scope='same actual complete projected shape menu, neutral PGM and exact new match-readout physical code, smallest JRA3 portable bytes; no likelihood',**R,offers=len(P),physical_cap=cap,full_range=[min(x[1]for x in P),max(x[1]for x in P)],neutral_range=[min(x[2]for x in P),max(x[2]for x in P)],neutral_admitted=sum(x[2]<=cap for x in P),full_admitted=sum(x[1]<=cap for x in P),full_price_counts=dict(Counter(x[1]for x in P)),codec=dict(bytes=len(p),magic=p[:4].decode(),program_bytes=len(program_body(m.K)),extra_routes=len(m.K.program.spec.ports)-len(S.routes),roundtrip=True))
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase291_virtual_price_diagnostic.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
