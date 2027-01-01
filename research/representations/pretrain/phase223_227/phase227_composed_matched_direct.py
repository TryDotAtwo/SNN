"""Matched direct readout over learned source and query operation bank,
no dynamic clause closure. Actual compact referenced operation subbank,
all observed scalar thresholds and proper free-head upper. TRAIN only."""
from pathlib import Path
from collections import Counter,defaultdict
from itertools import product
from fractions import Fraction as F
import json,sys,time,resource
from raw_lexical_odds import read_frames,put,get
from phase194_joint_local import read_local,read_jml
from phase190_structural_direct import features as old_features
from phase165_joint_raw_grammar import blob,readblob
from phase219_query_binding_bank import read as read_bank
from raw_typed_answer import AnswerRow,AnswerStats,compact_answer_wire,compact_answer_read
from causal_native_package import Reader,finish
from predictive_state_operations import Work,Refused,ticks
from matched_span_features import Feature,inputs,menu
from learned_span_operations import SpanBank

def wire(base,B,key,n,R,A):
 return b'JLD1'+blob(base)+blob(B.wire())+blob(key)+put(n)+b''.join(blob(compact_answer_wire(r,len(A)))for r in R)
def prefix(base,B,key,n):return b'JLD1'+blob(base)+blob(B.wire())+blob(key)+put(n)
def read(z):
 assert z[:4]==b'JLD1';base,i=readblob(z,4);jml,B0=read_local(base);_,_,M=read_jml(jml);b,i=readblob(z,i);B=SpanBank.read(b,M.G);key,i=readblob(z,i);K=Feature.read(key);n,i=get(z,i);R=[]
 for _ in range(2):
  w,i=readblob(z,i);C=Reader(w);r=compact_answer_read(C,len(B0.answers));finish(C,compact_answer_wire(r,len(B0.answers)));R.append(r)
 assert i==len(z)and wire(base,B,key,n,R,B0.answers)==z
 return M.G,B,K,n,tuple(R),B0

def run(sec,rec):
 t=time.perf_counter();I,Y=read_frames('prontoqa_train_inputs.jsonl','prontoqa_train_answers.jsonl');X=tuple((r['source'],r['query'])for r in I);old=Path('phase194_local_joint_direct.private.bin').read_bytes();base=Path('phase194_local_joint_baseline.private.bin').read_bytes();jml,(S,key0,n0,R0,B0)=read_local(old);_,_,M=read_jml(jml);B=read_bank(Path('phase225_composed_query_bank.private.bin').read_bytes(),M.G);A=B0.answers;J={y:i for i,y in enumerate(A)};bits=(len(I)*128).bit_length()+1;scale=1<<bits;W=Work(sys.maxsize,rec,sec);oldlo=oldhi=0;D=[];reason=None;stat=Counter();best=None;upper=None;F0=tuple(menu((0,1,2,7),(3,4,5,6,8)))
 try:
  for (s,q),y in zip(X,Y):
   D.append(inputs(M.G,B,s,q));r=R0[int(old_features(S,s,q,W).get(key0,0)>n0)];a,b=ticks(r.prob(A,y),bits);oldlo+=a;oldhi+=b;W.charge(1,kind='actual learned operator direct input')
  N=tuple(Y.count(y)for y in A)
  for x in F0:
   Q=defaultdict(list)
   for i,(s,q)in enumerate(D):Q[x.value(s,q)].append(i)
   P,K=x.compact(M.G,B);key=K.wire();C=list(N);L=[0]*len(A)
   for n in sorted(Q)[:-1]:
    for i in Q[n]:k=J[Y[i]];L[k]+=1;C[k]-=1
    T=tuple(L),tuple(C);stat['thresholds']+=1;U=0
    for h in T:
     m=sum(h)
     for c in h:
      if c:U+=c*ticks(F(c,m),bits)[1]
    floor=8*(len(prefix(base,P,key,n))+2-len(old))*scale;cap=U-oldlo-floor;upper=cap if upper is None else max(upper,cap)
    if cap<=max(0,best[0]if best else 0):stat['free_excluded']+=1;continue
    V=[]
    for h in T:
     e=AnswerStats(tuple((a,c)for a,c in zip(A,h)if c),bits);R={B0.default,AnswerRow.counts(e,A)}
     for z in range(1,e.N+1):R.add(AnswerRow.scaled(e,A,z));W.charge(1,kind='actual direct answer ticket offer')
     M0={}
     for r in R:
      v=e.score(r,A);nbyte=len(compact_answer_wire(r,len(A)));w=M0.get(nbyte)
      if w is None or v[0]>w[0][0]:M0[nbyte]=(v,r)
     V.append(tuple(M0.values()))
    for (a,r),(b,s) in product(*V):
     cp=wire(base,P,key,n,(r,s),A);fee=8*(len(cp)-len(old))*scale;l=a[0]+b[0]-oldhi-fee;h=a[1]+b[1]-oldlo-fee;stat['priced']+=1
     if l>max(0,best[0]if best else 0):best=(l,h,cp)
   W.charge(len(X),kind='actual matched direct threshold')
 except (Refused,MemoryError,RecursionError)as e:reason=str(e)
 out=dict(scope='actual matched learned-span direct control against strongest JDL1, no closure or TEST',frames=len(D),expected_frames=len(X),feature_offers=len(F0),stats=dict(stat),complete=reason is None,reason=reason,max_free_paid_upper_bits=None if upper is None else upper/scale,winner=bool(best),seconds=time.perf_counter()-t)
 if best:
  l,h,cp=best;G,Q,K,n,R,B1=read(cp);a=b=hits=0;W2=Work(sys.maxsize,rec,sec)
  for (s,q),y in zip(X,Y):
   r=R[int(K.value(*inputs(G,Q,s,q))>n)];x=R0[int(old_features(S,s,q,W2).get(key0,0)>n0)];u,v=ticks(r.prob(A,y)/x.prob(A,y),bits);a+=u;b+=v;hits+=r.map(A)==y
  fee=8*(len(cp)-len(old))*scale;assert max(a-fee,l)<=min(b-fee,h)and a-fee>0;out.update(winner_bytes=len(cp),paid_gain=[(a-fee)/scale,(b-fee)/scale],hits=hits);Path('phase227_composed_matched_direct.private.bin').write_bytes(cp)
 out['peak_RSS_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;return out
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase227_composed_matched_direct.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
