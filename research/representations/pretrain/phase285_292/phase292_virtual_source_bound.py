"""Actual virtual derived source geometry and paid free-head bounds.
Virtual operation preserves every raw row/address; raw-only old counts
unchanged. All 65 virtual projections jointly granted for a broad upper.
Each actual single projected count plus all old 24 raw counts priced
at its actual neutral operation fee; no fitted answer head or new codec.
"""
import sys,json,pickle,time,resource
from pathlib import Path
from collections import Counter
from fractions import Fraction as F
from math import ceil
from phase288_operation_activation import setup
from phase190_structural_direct import features
from raw_lexical_odds import read_frames
from predictive_state_operations import ticks
from recurrent_answer_trace import Tape,Chart
from recurrent_answer_model import Model
from recurrent_answer_codec import wire,read
from phase291_virtual_relations_acquire import build
from pst_exposure_upper import Stats,mixture_upper
from virtual_terminal_counts import evaluate
def run(sec,records):
 d=setup(sec,records);t=d['t'];base=d['base'];old=d['old'];source=d['source'];w=d['w'];S=d['S'];L=d['L'];W=d['W'];K=d['K'];B=d['B'];G0=d['G0'];key=d['key'];n0=d['n0'];rows=d['rows'];reads=d['reads'];bits=24;Z=1<<bits
 a,b,c,P=pickle.loads(Path('phase291_virtual_price_diagnostic.private.bin').read_bytes());assert(a,b,c)==(old,source,w)
 V=tuple(o for o,f,n in P);models=[]
 for o in V:
  M,A=build(S,o);models.append(read(wire(Model(base,M,A))))
 with Tape(S,L,W,source)as T:
  for i,R in enumerate(d['T0']):T.add_events(R,i,source_verified=True)
  T.seal(len(T.frames))
  with Chart(T,K,checkpoints=False)as Q:R=Q.run(K,reads)
  H=evaluate(T,V,decoded=tuple(models));assert H.complete,len(H.rows)
  I,Y=read_frames('prontoqa_train_inputs.jsonl','prontoqa_train_answers.jsonl');assert len(Y)==len(T.frames)==len(H.rows)==len(R.rows)
  J={y:i for i,y in enumerate(B.answers)};Y=tuple(J[y] for y in Y);By=[]
  for r,y in zip(I,Y):
   p=rows[int(features(G0,r['source'],r['query'],W).get(key,0)>n0)].prob(B.answers,B.answers[y]);By.append(p)
  inv=tuple(ceil(F(Z,p))for p in By);ceiling=sum(ticks(1/p,bits)[1]for p in By)
  def ub(X):
   A={}
   for x,y,q in zip(X,Y,inv):
    W.charge(1+len(x),kind='actual virtual compatible count free head')
    if x not in A:A[x]=Stats(Z)
    A[x].add(y,1,q)
   return min(ceiling,sum(mixture_upper(z,bits)[0]for z in A.values()))
  VV=tuple(tuple(x)for x in H.rows);oldrows=tuple(tuple(x)for x in R.rows);full=ub(tuple(a+b for a,b in zip(oldrows,VV)));D=[]
  for j,(o,f,n)in enumerate(P):
   x=tuple(a+(b[j],)for a,b in zip(oldrows,VV));u=ub(x);D.append((j,u,8*(n-len(base))*Z,8*(f-len(base))*Z,len(set(x))))
  Path('phase292_virtual_bound.private.bin').write_bytes(pickle.dumps((old,source,w,tuple(D)),protocol=5))
  return dict(scope='all 65 actual independent projected count readouts + full original 24 count bank broad free-head source bound, single-operation paid min neutral tariffs, not all virtual programs',frames=len(Y),complete=H.complete,geometry=H.receipt,offers=len(D),broad_raw_upper_bits=full/Z,broad_same_schema_floor_paid_bits=full/Z-336,max_single_raw_upper_bits=max(u for j,u,n,f,k in D)/Z,max_single_after_neutral_fee_bits=max(u-n for j,u,n,f,k in D)/Z,max_single_after_ideal_raw_schema_floor_bits=max(u for j,u,n,f,k in D)/Z-336,single_open_neutral=sum(u>n for j,u,n,f,k in D),max_single_classes=max(k for j,u,n,f,k in D),seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase292_virtual_source_bound.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
