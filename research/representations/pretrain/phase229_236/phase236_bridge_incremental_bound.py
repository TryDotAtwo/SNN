"""Exact fixed-strongest-direct query control for actual connected bridge
recipes. Source and TRAIN answers scored separately. No heldout.
"""
import sys,time,json,base64,hashlib
from pathlib import Path
from fractions import Fraction as F
from causal_native_package import Reader,finish
from phase234_query_library import decode
from phase194_joint_local import read_local,read_jml
from learned_span_operations import SpanBank
from causal_join_emitter import View,Recipe
from jml_field_mass import field_masses
from phase190_structural_direct import features
from predictive_state_operations import Work,ticks
from joint_latent_parse import Limits
from raw_lexical_odds import read_frames,put
from phase165_joint_raw_grammar import blob

def run(sec,records):
 t=time.perf_counter();inp=Path('prontoqa_train_inputs.jsonl');I,Y=read_frames(str(inp),'prontoqa_train_answers.jsonl');X=tuple((r['source'],r['query'])for r in I);cp=Path('phase234_causal_query_library.private.bin').read_bytes();old,bank,G,D,w=decode(cp);jml,(S,key,n,rows,B)=read_local(old);pp,g,M=read_jml(jml);assert G.wire()==M.G.wire();R=Reader(Path('phase235_causal_bridge_recipes.private.bin').read_bytes());assert R.raw(4)==b'CQB1' and SpanBank.read(R.blob(),G).wire()==bank.wire() and R.blob()==hashlib.sha256(inp.read_bytes()).digest();Z=[]
 for _ in range(R.uint()):
  b=R.blob();r=Reader(b);x=Recipe.read(r,G);finish(r,x.wire(G));R.uint()
  if x not in set(x.independent()):Z.append(x)
 assert R.i==len(R.z);Q=tuple(field_masses(X,pp,F(*g),Path('phase170_ppm_byte.private.bin').read_bytes(),Path('phase192_structured_local_ratio.private.bin').read_bytes(),trusted=True,select=(1,)));bits=24;scale=1<<bits;L=Limits(sys.maxsize,records,sec);W=Work(sys.maxsize,records,sec);out=[];H=[dict(provider=0,query_hits=0,query_upper=0,conditional_answer_upper=0,joint_field_upper=0)for z in Z]
 for (s,q),y,(_,j,(lo,hi)) in zip(X,Y,Q):
  with View(G,bank,((0,s),),1,L,cache_cells=records)as V:
   a=w[0]*lo;b=w[0]*hi
   for x,v in zip(D,w[1:]):
    n0,h,_=x.counts(V,q)
    if n0:a+=v*F(h,n0);b+=v*F(h,n0)
    else:a+=v*lo;b+=v*hi
   a/=sum(w);b/=sum(w);assert 0<a<=b
   by=rows[int(features(S,s,q,W).get(key,0)>n)].prob(B.answers,y)
   for x,o in zip(Z,H):
    z,h,_=x.counts(V,q);o['provider']+=bool(z);o['query_hits']+=bool(h)
    if h:
     r=F(h,z)/a;o['query_upper']+=ticks(max(F(1),r),bits)[1];o['joint_field_upper']+=ticks(max(F(1),r/by),bits)[1];o['conditional_answer_upper']+=ticks(1/by,bits)[1]
 for x,o in zip(Z,H):
  # Actual fixed-current CP embedding for adding one positive recipe;
  # shortest possible ULEB reserve/gate fields. Unchanged learned bank.
  m=len(b'JQB1'+blob(cp)+blob(x.wire(G))+put(1)+put(2))-len(cp)
  out.append(dict(provider_frames=o['provider'],query_hits=o['query_hits'],query_raw_upper_bits=o['query_upper']/scale,conditional_answer_raw_upper_bits=o['conditional_answer_upper']/scale,joint_raw_upper_bits=o['joint_field_upper']/scale,minimum_incremental_query_cp_bytes=m,query_paid_upper_bits=o['query_upper']/scale-8*m,joint_paid_upper_before_answer_code=o['joint_field_upper']/scale-8*m))
 return dict(scope='actual complete TRAIN fixed JQG2 strongest direct marginal+JDL1 answer; any one new genuine bridge branch, old fallback on zero providers; all-rate upper for fixed base only, not refitted arbitrary other architecture',frames=len(X),bridges=len(Z),cases=out,seconds=time.perf_counter()-t)
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase236_bridge_incremental_bound.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
