"""Actual completed-source virtual query donor proper source screen.
No answers or heldout. Same strongest JQG2 source/query law with fixed old
reserve; exact whole-field likelihood, actual physical JVQ1 price.
"""
import pickle,json,sys,time,hashlib,base64,resource
from pathlib import Path
from fractions import Fraction as F
from dataclasses import replace
from phase244_latent_key_geometry import load,current
from context_key_graph import Schema
from recurrent_answer_trace import Tape
from virtual_query_donors import count_panel,Model
from causal_join_emitter import View
from jml_field_mass import field_masses
from phase233_causal_query_fit import ratio,fit_rate
from joint_latent_parse import Limits,Refused
from predictive_state_operations import Work,ticks
def run(sec,records):
 t=time.perf_counter();base,bank,G,D,wgt,pp,g,src=load();w,old,source,T0=pickle.loads(Path('phase280_recurrent_event_tape.private.bin').read_bytes());a,b,c,O,P=pickle.loads(Path('phase296_virtual_query_offers.private.bin').read_bytes());i=Path('prontoqa_train_inputs.jsonl');assert (a,b,c)==(old,source,w)and old==hashlib.sha256(base).hexdigest()and source==hashlib.sha256(i.read_bytes()).hexdigest()
 X=tuple((base64.b64decode(r['source'],validate=True),base64.b64decode(r['query'],validate=True))for r in map(json.loads,i.open()));assert len(X)==len(T0)
 B=tuple(field_masses(X,pp,F(*g),Path('phase170_ppm_byte.private.bin').read_bytes(),Path('phase192_structured_local_ratio.private.bin').read_bytes(),trusted=True,select=(1,)))
 S=Schema.read(w,G,bank);L=Limits(sys.maxsize,records,sec);W=Work(sys.maxsize,records,sec);bits=24;Z=1<<bits
 donors=tuple(dict.fromkeys(v for d,n,m in P for v in(d,replace(d,detached=True))))
 def contexts(T):
  for f,(s,q),(_,j,bx)in zip(T.frames,X,B):
   with View(G,bank,((0,s),),1,L,cache_cells=records)as V:yield f.token,V,q,current(V,D,wgt,q,bx)
 with Tape(S,L,W,source)as T:
  for k,V in enumerate(T0):T.add_events(V,k,source_verified=True)
  T.seal(len(T0));H=count_panel(T,O,donors,contexts(T));assert H.complete,len(H.rows)
  Path('phase297_virtual_query_counts.private.bin').write_bytes(pickle.dumps((old,source,w,donors,H.rows,H.old),protocol=5))
  U=[];winner=None;R=0;reason=None
  for j,d in enumerate(donors):
   try:
    L.charge(1);v=tuple(ratio(n,h,*p)for (n,h),p in zip((r[j]for r in H.rows),H.old));fee=8*(len(Model(base,d,1,1).wire(G))-len(base))*Z
    rawU=sum(ticks(max(F(1),hi),bits)[1]for lo,hi in v);u=rawU-fee;best=None
    if u>0:
     R+=1;fit=fit_rate(v,bits);u=min(x[3]for x in fit)-fee
     for rate,lo,hi,x in fit:
      cp=Model(base,d,rate.denominator-rate.numerator,rate.numerator).wire(G);f=8*(len(cp)-len(base))*Z;v0=(lo-f,hi-f,cp,rate)
      if best is None or v0[0]>best[0]:best=v0
    U.append((j,rawU,u,best))
    if best and best[0]>0 and (winner is None or best[0]>winner[0]):winner=best
   except (Refused,MemoryError)as e:reason=str(e);break
  Path('phase297_virtual_query_fit.private.bin').write_bytes(pickle.dumps((old,source,w,tuple(U)),protocol=5))
  verified=False
  if winner is not None:
   M=Model.read(winner[2]);A=C=0
   for f,(s,q),bx in zip(T.frames,X,H.old):
    with View(G,bank,((0,s),),1,L,cache_cells=records)as V:
     lo,hi=M.target(V,q,bx);A+=ticks(lo/bx[1],bits)[0];C+=ticks(hi/bx[0],bits)[1]
   fee=8*(len(winner[2])-len(base))*Z;assert A-fee>0 and max(A-fee,winner[0])<=min(C-fee,winner[1]);verified=True;Path('phase297_virtual_query_winner.private.bin').write_bytes(winner[2])
  return dict(scope='actual full TRAIN completed-source proper virtual whole-query donor, same strongest JQG2 and answer law, exact full candidate fee; coupled and detached same marginals, single donor all-rate continuum upper',complete=len(U)==len(donors),frames=len(T.frames),donors=len(donors),scored=len(U),count_receipt=H.receipt,perfect_screen_survivors=R,all_rate_excluded=sum(u<=0 for j,r,u,b in U),max_perfect_paid_upper_bits=max((r-8*(len(Model(base,donors[j],1,1).wire(G))-len(base))*Z)/Z for j,r,u,b in U),max_all_rate_paid_upper_bits=max(u/Z for j,r,u,b in U),winner=winner is not None,best_paid_bits=[winner[0]/Z,winner[1]/Z]if winner else None,best_bytes=len(winner[2])if winner else None,verified=verified,reason=reason,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase297_virtual_query_fit.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
