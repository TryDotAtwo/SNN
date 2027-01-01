"""Actual TRAIN strongest direct control with data-born span relation features.
Source-only feature generation, then all actual scalar thresholds,
free proper head upper and exact physical code acceptance. No TEST.
"""
from pathlib import Path
from collections import Counter,defaultdict
from itertools import product
from fractions import Fraction as F
import json,sys,time,resource
from raw_lexical_odds import read_frames,put,get
from phase194_joint_local import read_local,read_jml
from phase190_structural_direct import features as old_features
from phase165_joint_raw_grammar import blob,readblob
from raw_typed_answer import AnswerRow,AnswerStats,compact_answer_wire,compact_answer_read
from causal_native_package import Reader,finish
from predictive_state_operations import Work,Refused,ticks
from span_relational_features import features

def wire(base,key,n,R,A):
 return b'JBD1'+blob(base)+blob(key)+put(n)+b''.join(blob(compact_answer_wire(r,len(A)))for r in R)
def read(z):
 assert z[:4]==b'JBD1';base,i=readblob(z,4);jml,B=read_local(base);p,g,M=read_jml(jml);key,i=readblob(z,i);n,i=get(z,i);R=[]
 for _ in range(2):
  w,i=readblob(z,i);C=Reader(w);r=compact_answer_read(C,len(B.answers));finish(C,compact_answer_wire(r,len(B.answers)));R.append(r)
 assert i==len(z)and wire(base,key,n,R,B.answers)==z
 return M.G,key,n,tuple(R),B

def run(sec,rec):
 t=time.perf_counter();I,Y=read_frames('prontoqa_train_inputs.jsonl','prontoqa_train_answers.jsonl');X=tuple((r['source'],r['query'])for r in I);old=Path('phase194_local_joint_direct.private.bin').read_bytes();base=Path('phase194_local_joint_baseline.private.bin').read_bytes();jml,(S,key0,n0,R0,B)=read_local(old);_,_,M=read_jml(jml);A=B.answers;J={y:i for i,y in enumerate(A)};bits=(len(I)*128).bit_length()+1;scale=1<<bits;W=Work(sys.maxsize,rec,sec);oldlo=oldhi=0;data=[];geo=Counter();reason=None;stat=Counter();best=None;upper=None
 try:
  for (s,q),y in zip(X,Y):
   z,g=features(M.G,s,q);data.append(z);geo.update(g);r=R0[int(old_features(S,s,q,W).get(key0,0)>n0)];a,b=ticks(r.prob(A,y),bits);oldlo+=a;oldhi+=b;W.charge(1+len(z),kind='actual span relation features')
  N=tuple(Y.count(y)for y in A);keys=sorted({k for z in data for k in z})
  for k in keys:
   D=defaultdict(list)
   for i,z in enumerate(data):D[z.get(k,0)].append(i)
   C=list(N);P=[0]*len(A)
   for n in sorted(D)[:-1]:
    for i in D[n]:x=J[Y[i]];P[x]+=1;C[x]-=1
    T=tuple(P),tuple(C);stat['thresholds']+=1;U=0
    for h in T:
     m=sum(h)
     for c in h:
      if c:U+=c*ticks(F(c,m),bits)[1]
    # Every valid wire includes actual fixed prefix and two blob
    # length fields; omit row payload entirely to maintain lower.
    floor=8*(len(b'JBD1'+blob(base)+blob(k)+put(n))+2-len(old))*scale
    cap=U-oldlo-floor;upper=cap if upper is None else max(upper,cap)
    if cap<=max(0,best[0]if best else 0):stat['free_excluded']+=1;continue
    S0=[]
    for h in T:
     e=AnswerStats(tuple((a,c)for a,c in zip(A,h)if c),bits);V={B.default,AnswerRow.counts(e,A)}
     for z in range(1,e.N+1):V.add(AnswerRow.scaled(e,A,z));W.charge(1,kind='actual proper answer ticket offers')
     F0={}
     for r in V:
      v=e.score(r,A);nbyte=len(compact_answer_wire(r,len(A)));a=F0.get(nbyte)
      if a is None or v[0]>a[0][0]:F0[nbyte]=(v,r)
     S0.append(tuple(F0.values()))
    for (a,r),(b,s) in product(*S0):
     cp=wire(base,k,n,(r,s),A);fee=8*(len(cp)-len(old))*scale;l=a[0]+b[0]-oldhi-fee;h=a[1]+b[1]-oldlo-fee;stat['priced']+=1
     if l>max(0,best[0]if best else 0):best=(l,h,cp)
   W.charge(len(X),kind='actual span relation threshold histogram')
 except (Refused,MemoryError,RecursionError)as e:reason=str(e)
 out=dict(scope='actual source-born span relation graph scalar threshold direct control vs strongest JDL1, no TEST or external labels',frames=len(data),expected_frames=len(X),geometry=dict(geo),stats=dict(stat),complete=reason is None,reason=reason,max_free_paid_upper_bits=None if upper is None else upper/scale,winner=bool(best),seconds=time.perf_counter()-t)
 if best:
  l,h,cp=best;G,k,n,R,B0=read(cp);a=b=hits=0;W2=Work(sys.maxsize,rec,sec)
  for (s,q),y in zip(X,Y):
   z,_=features(G,s,q);r=R[int(z.get(k,0)>n)];x=R0[int(old_features(S,s,q,W2).get(key0,0)>n0)];u,v=ticks(r.prob(A,y)/x.prob(A,y),bits);a+=u;b+=v;hits+=r.map(A)==y
  fee=8*(len(cp)-len(old))*scale;assert max(a-fee,l)<=min(b-fee,h)and a-fee>0;out.update(winner_bytes=len(cp),paid_gain=[(a-fee)/scale,(b-fee)/scale],hits=hits);Path('phase213_span_direct.private.bin').write_bytes(cp)
 out['peak_RSS_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;return out
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase213_span_direct_fit.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
