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
from recurrent_answer_fit import fit_structure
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
  O=[];winner=None
  for prior_only in (False,True):
   with Chart(T,K,prior_only=prior_only,checkpoints=False)as Q:
    H=fit_structure(Q,base,K,B.answers,Y,By,bits,source,oldid,required=0,physical=cap,verify=verify,wire_model=wire,stop_verified=True)
    d=dict(prior_only=prior_only,upper_bits=H['upper']/Z,excluded=H['excluded'],trace=H['trace'],stats=H['stats'],reason=H.get('reason'))
    A=H['best']
    if A is not None:
     d.update(cp_bytes=len(A.offers[0].cp),best_paid_bits=[v/Z for v in A.offers[0].paid],raw_gain_bits=[v/Z for v in A.offers[0].score['joint']],verified=A.verified is not None)
     if A.verified is not None:
      z=A.verified;Path('phase282_recurrent_'+('prior'if prior_only else 'query')+'_winner.private.bin').write_bytes(z['cp'])
      if winner is None or z['paid'][0]>winner['paid'][0]:winner=z
    O.append(d);print('actual recurrent answer baseline',d,flush=True)
 return dict(scope='actual TRAIN append-only recurrent answer, 9 data-born query-source pair/singleton motifs, fixed accepted input, full physical JRA2 source fit; prior-only matched control',frames=N,patterns=len(patterns),max_full_cp_bytes=cap,results=O,winner=winner is not None,best_paid_bits=[v/Z for v in winner['paid']]if winner else None,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase282_recurrent_answer_append.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
