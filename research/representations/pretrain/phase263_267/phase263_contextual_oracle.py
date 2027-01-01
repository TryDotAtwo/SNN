"""Actual TRAIN upper only, no contextual graph until shared oracle stays open."""
import sys,time,json,hashlib,resource
from pathlib import Path
from fractions import Fraction as F
from raw_lexical_odds import read_frames
from phase244_latent_key_geometry import load
from phase234_query_library import decode
from phase194_joint_local import read_local
from phase190_structural_direct import features
from jml_field_mass import field_masses
from joint_latent_parse import Limits,Refused
from predictive_state_operations import Work,Refused as WRef
from causal_join_emitter import View
from context_key_pilot import oracle_upper,shared_mixture_upper
def run(sec,records):
 t=time.perf_counter();I,Y=read_frames('prontoqa_train_inputs.jsonl','prontoqa_train_answers.jsonl');X=tuple((r['source'],r['query'])for r in I);base,bank,G,D,w,pp,g,src=load();old,*_=decode(base);_,(S0,key,n0,rows,B0)=read_local(old)
 bits=24;Z=1<<bits;L=Limits(sys.maxsize,records,sec);W=Work(sys.maxsize,records,sec);out=[];hits=[0]*len(D)
 Q=field_masses(X,pp,F(*g),Path('phase170_ppm_byte.private.bin').read_bytes(),Path('phase192_structured_local_ratio.private.bin').read_bytes(),trusted=True,select=(1,))
 for i,((s,q),y,(k,j,bx)) in enumerate(zip(X,Y,Q)):
  assert i==k and j==1
  by=rows[int(features(S0,s,q,W).get(key,0)>n0)].prob(B0.answers,y)
  a,b=w[0]*bx[0],w[0]*bx[1];h=[]
  with View(G,bank,((0,s),),1,L,cache_cells=records)as V:
   for r,v in zip(D,w[1:]):
    n,z,_=r.counts(V,q);h.append(z)
    if n:a+=v*F(z,n);b+=v*F(z,n)
    else:a+=v*bx[0];b+=v*bx[1]
  for l,z in enumerate(h):hits[l]+=bool(z)
  out.append((1,oracle_upper(h,bx,(a/sum(w),b/sum(w)),(by,by))))
 assert len(out)==len(X)==len(Y)
 B=shared_mixture_upper(out,bits,W,L,fee_floor=0,required=0,expected_frames=len(X),complete=True)
 return dict(scope='actual TRAIN source raw full-render support, both shared expert rates, ideal answer, zero minimum fee safe, does not claim actual fit',frames=len(X),hits=hits,upper_bits=B.upper/Z,paid_upper_bits=B.paid_upper/Z,stats=B.stats,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 x=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase263_contextual_oracle.json').write_text(json.dumps(x,indent=2));print(json.dumps(x))
