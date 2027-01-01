"""Actual input-only typed incidence stable quotient, perfect answer upper. No new evaluation data."""
import sys,time,json,hashlib,resource
from pathlib import Path
from fractions import Fraction as F
from raw_lexical_odds import read_frames
from phase244_latent_key_geometry import load,current
from phase234_query_library import decode
from phase194_joint_local import read_local
from phase190_structural_direct import features
from jml_field_mass import field_masses
from joint_latent_parse import Limits,Refused
from predictive_state_operations import Work,Refused as WRef
from causal_join_emitter import View
from context_key_graph import GraphSet,Port
from context_key_pilot import schema_from_recipes,stable_upper,shared_mixture_upper
from dynamic_clause_memory import Ref
def run(sec,records):
 t=time.perf_counter();inp=Path('prontoqa_train_inputs.jsonl');I,Y=read_frames(str(inp),'prontoqa_train_answers.jsonl');X=tuple((r['source'],r['query'])for r in I);base,bank,G,D,w,pp,g,src=load();old,*_=decode(base);_,(S0,key,n0,rows,B0)=read_local(old)
 bits=24;Z=1<<bits;L=Limits(sys.maxsize,records,sec);W=Work(sys.maxsize,records,sec);out=[];source=hashlib.sha256(inp.read_bytes()).hexdigest();routes=sorted({a.route for r in D for a in r.atoms});S=schema_from_recipes(G,bank,D,extra=tuple((r,tuple(Port(Ref.call(i,Ref.completed(0,1)))for i in src))for r in routes))
 C=GraphSet(S,L,W,source);geom=None;reason=None;U=None
 try:
  for i,(s,q) in enumerate(X):
   with View(G,bank,((0,s),),1,L,cache_cells=records)as V:C.add(V,i)
  C.seal(len(X));Q=C.refine(retain_history=False);geom=C.aggregate(Q);print('stable actual geometry',geom,flush=True)
  if not Q.stable:raise Refused('actual stable graph not completed')
  B=field_masses(X,pp,F(*g),Path('phase170_ppm_byte.private.bin').read_bytes(),Path('phase192_structured_local_ratio.private.bin').read_bytes(),trusted=True,select=(1,))
  for i,((s,q),y,(k,j,bx)) in enumerate(zip(X,Y,B)):
   assert i==k and j==1;by=rows[int(features(S0,s,q,W).get(key,0)>n0)].prob(B0.answers,y)
   with View(G,bank,((0,s),),1,L,cache_cells=records)as V:
    R,_=stable_upper(V,D,q,bx,current(V,D,w,q,bx),(by,by),C,Q,i,i)
   out.append((1,R))
  assert len(out)==len(X)==len(Y)
  T=shared_mixture_upper(out,bits,W,L,fee_floor=0,required=0,expected_frames=len(X),complete=True);U=dict(upper_bits=T.upper/Z,stats=T.stats)
 except (Refused,WRef,MemoryError,RecursionError)as ex:reason=str(ex)
 finally:C.close()
 return dict(scope='actual TRAIN stable local contextual incidence quotient, all offered source port choices, shared two-expert ideal answer upper, no physical fee or candidate fit',geometry=geom,complete=U is not None,reason=reason,frames=len(out),upper=U,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 x=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase264_contextual_stable.json').write_text(json.dumps(x,indent=2));print(json.dumps(x))
