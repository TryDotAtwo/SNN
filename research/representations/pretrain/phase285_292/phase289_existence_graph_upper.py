"""Actual source-only append-only recurrent relational answer baseline.
Private chronological tape and input-only motif definitions reused.
Exact fixed accepted JQG2 input law, proper raw answer head/physical CP.
"""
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
from append_existence_graph_upper import upper
from recurrent_answer_model import Model
from recurrent_answer_codec import wire,read
from weak_answer_witness import Replay

def run(sec,records):
 t=time.perf_counter();base,bank,G,*_=load();S0,oldid,source,T0=pickle.loads(Path('phase280_recurrent_event_tape.private.bin').read_bytes());o,s,b,patterns=pickle.loads(Path('phase281_recurrent_patterns.private.bin').read_bytes());assert (o,s,b)==(oldid,source,S0)and oldid==hashlib.sha256(base).hexdigest() and source==hashlib.sha256(Path('prontoqa_train_inputs.jsonl').read_bytes()).hexdigest()
 S=Schema.read(S0,G,bank);L=Limits(sys.maxsize,records,sec);W=Work(sys.maxsize,records,sec);bits=24;Z=1<<bits;K=materialize(S,patterns,());old,*_=decode(base);_,(G0,key,n0,rows,B)=read_local(old)
 with Tape(S,L,W,source)as T:
  for i,V in enumerate(T0):T.add_events(V,i,source_verified=True)
  T.seal(len(T0));del T0
  I,Y=read_frames('prontoqa_train_inputs.jsonl','prontoqa_train_answers.jsonl');assert len(I)==len(Y)==len(T.frames);By=[]
  for r,y in zip(I,Y):
   b=rows[int(features(G0,r['source'],r['query'],W).get(key,0)>n0)].prob(B.answers,y);By.append((b,b))
  cap=len(base)+sum(ticks(1/b[0],bits)[1]for b in By)//(8*Z);N=len(I)
  def verify(cp):
   M=read(cp);a=b=0;n=0
   for r,y,q in zip(I,Y,By):
    v=M.ratio(((0,r['source']),(1,r['query'])),y,q,L)
    a+=ticks(v[0],bits)[0];b+=ticks(v[1],bits)[1];n+=1
   return Replay(cp,source,oldid,bits,n,(a,b))
  fee=8*(len(wire(Model(base,K,())))-len(base))*Z;O=[]
  for prior_only,bind_query in ((False,False),):
   H=upper(T,B.answers,Y,By,bits,fee_floor=fee,required=0,prior_only=prior_only,bind_query=bind_query,positive_existence_certified=True)
   for label in ('upper','paid_upper'):H[label]=H[label]/Z
   O.append(H)
 return dict(scope='actual complete TRAIN equality-only positive existential support after exact typed one-vertex retractions and graph iso over same declared schema and physical JRA2 code floor, not arbitrary lexical observers',frames=N,min_active_fee_bits=fee/Z,results=O,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase289_existence_graph_upper.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
