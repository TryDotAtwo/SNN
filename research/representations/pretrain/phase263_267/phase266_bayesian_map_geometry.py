"""Actual source-only decision geometry for persistent learned latent-map posterior.
Explicit route resource exclusion, not symbolic exact inference or model exclusion.
"""
import sys,time,json,base64,hashlib,resource
from pathlib import Path
from fractions import Fraction as F
from phase244_latent_key_geometry import load,current
from phase234_query_library import decode
from phase194_joint_local import read_local
from jml_field_mass import field_masses
from joint_latent_parse import Limits
from predictive_state_operations import Work
from causal_join_emitter import View
from latent_join_keys import Problem,Feature,Panel
from dynamic_clause_memory import Ref
from bayesian_map_head import Model,Bucket
from jbm_exchangeability_geometry import geometry_probe
def run(sec,records):
 t=time.perf_counter();inp=Path('prontoqa_train_inputs.jsonl');X=tuple((base64.b64decode(r['source'],validate=True),base64.b64decode(r['query'],validate=True))for r in map(json.loads,inp.open()));base,bank,G,D,w,pp,g,src=load();old,*_=decode(base);_,A=read_local(old);B=A[-1]if isinstance(A,tuple)else A
 z=max(json.load(open('phase250_merged_all_class_joint_bound.json'))['families'],key=lambda a:a['perfect_joint_all_class_paid_upper']);k=z['recipe'];ids=tuple(z['features']);f=tuple(Feature(i,Ref.call(i,Ref.completed(0,1)))for i in ids);P0=Problem(G,bank,D[k],f);source=hashlib.sha256(inp.read_bytes()).hexdigest();oldtok=hashlib.sha256(base).hexdigest();L=Limits(sys.maxsize,records,sec);W=Work(sys.maxsize,records,sec);P=Panel(P0,L,W,24,source,oldtok)
 R=[]
 try:
  Q=field_masses(X,pp,F(*g),Path('phase170_ppm_byte.private.bin').read_bytes(),Path('phase192_structured_local_ratio.private.bin').read_bytes(),trusted=True,select=(1,))
  for i,((s,q),(j,m,bx)) in enumerate(zip(X,Q)):
   assert i==j and m==1
   with View(G,bank,((0,s),),1,L,cache_cells=records)as V:P.add(V,q,bx,current(V,D,w,q,bx),i)
  P.seal(len(X))
  for local in (False,True):
   for buckets in ((),tuple(Bucket(g,0,None)for g in sorted(P0.groups))):
    M=Model(base,bank,D[k],f,B.answers,2,F(1,2),buckets=buckets,head=True,local=local);a=geometry_probe(P,M,L,source_token=source,old_token=oldtok,state_cap=records,owner_certified=True,stop_on_cap=True);R.append(dict(buckets=bool(buckets),cp_bytes=len(M.wire()),**a))
    print('actual map geometry',local,bool(buckets),a['explicit_table_excluded'],a['first_excluded_frame'],flush=True)
 finally:P.close()
 return dict(scope='actual complete TRAIN input-only feature chart, 2 symmetric anonymous classes, independent and KT shared bucket prior, persistent vs local different laws; explicit state table exclusion only',recipe=k,features=ids,results=R,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase266_bayesian_map_geometry.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
