"""Actual TRAIN local map redraw and persistent shared KT prior/head.
One interior gate proposal; exact independent reference, may refuse resources.
No prospective data or fitted map; report partial only if refused.
"""
import sys,time,json,hashlib,resource
from pathlib import Path
from fractions import Fraction as F
from dataclasses import asdict
from raw_lexical_odds import read_frames
from phase244_latent_key_geometry import load,current
from phase234_query_library import decode
from phase194_joint_local import read_local
from phase190_structural_direct import features
from jml_field_mass import field_masses
from joint_latent_parse import Limits
from predictive_state_operations import Work
from causal_join_emitter import View
from latent_join_keys import Problem,Feature,Panel
from dynamic_clause_memory import Ref
from bayesian_map_head import Model,Bucket
from bayesian_map_head_source import upper
from jbm_factor_tape import collect
from jbm_static_local_bound import bound
from causal_native_package import u
def run(sec,records):
 t=time.perf_counter();inp=Path('prontoqa_train_inputs.jsonl');I,Y=read_frames(str(inp),'prontoqa_train_answers.jsonl');X=tuple((r['source'],r['query'])for r in I);base,bank,G,D,w,pp,g,src=load();old,*_=decode(base);_,(S0,key,n0,rows,B)=read_local(old)
 z=max(json.load(open('phase250_merged_all_class_joint_bound.json'))['families'],key=lambda a:a['perfect_joint_all_class_paid_upper']);k=z['recipe'];ids=tuple(z['features']);f=tuple(Feature(i,Ref.call(i,Ref.completed(0,1)))for i in ids);P0=Problem(G,bank,D[k],f);source=hashlib.sha256(inp.read_bytes()).hexdigest();oldtok=hashlib.sha256(base).hexdigest();L=Limits(sys.maxsize,records,sec,bits=2**22);W=Work(sys.maxsize,records,sec);P=Panel(P0,L,W,24,source,oldtok);Z=1<<P.bits;By=[]
 R=None;T=None
 try:
  Q=field_masses(X,pp,F(*g),Path('phase170_ppm_byte.private.bin').read_bytes(),Path('phase192_structured_local_ratio.private.bin').read_bytes(),trusted=True,select=(1,))
  for i,((s,q),y,(j,m,bx)) in enumerate(zip(X,Y,Q)):
   assert i==j and m==1;b=rows[int(features(S0,s,q,W).get(key,0)>n0)].prob(B.answers,y);By.append((b,b))
   with View(G,bank,((0,s),),1,L,cache_cells=records)as V:P.add(V,q,bx,current(V,D,w,q,bx),i)
  P.seal(len(X));A={y:i for i,y in enumerate(B.answers)};M=Model(base,bank,D[k],f,B.answers,2,F(1,2),buckets=tuple(Bucket(g,0,None)for g in sorted(P0.groups)),head=True,local=True)
  reference=bytes.fromhex(oldtok);targets=tuple(A[y]for y in Y);By=tuple(By)
  U=upper(P,M,By,L)
  T=collect(P,M,targets,By,L,reference,source_token=source,old_token=oldtok,scope_for=lambda f:u(f.token),owner_certified=True,keep_query=False)
  rec=T.receipt();print('actual complete positive factor tape',rec,flush=True)
  R=None
  if T.complete:
   R=bound(T,M,source_token=source,old_token=oldtok,reference=reference,owner_certified=True,previous_upper=U,upper_certified=True,stop_on_point=True)
   # Retain private exact coefficients only if posterior decision remains open.
   if not R['excluded']:
    import pickle
    Path('phase275_factor_tape.private.bin').write_bytes(pickle.dumps((M.binding(),source,oldtok,reference,T.bits,T.priors,T.frames),protocol=5))
   for k in ('upper','paid_upper','fee','point_lower','point_paid_lower'):
    if R.get(k) is not None:R[k]=R[k]/Z
  q=dict(tape=rec,static=R,universal_bound=U/Z,cp_bytes=len(M.wire()))
 finally:
  if T is not None:T.close()
  P.close()
 return dict(scope='actual TRAIN complete positive local JBM1 frame factor tape and certified all-static upper, fixed actual gate1/2, prior marginal bounded; not a Bayes point estimate',recipe=k,features=ids,result=q,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase275_bayesian_static_bound.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
