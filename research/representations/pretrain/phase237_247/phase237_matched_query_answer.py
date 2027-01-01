"""Actual same-input matched answer fit on accepted JQG2 TRAIN.
No TEST; old query probability state and JDL1 conditional control fixed.
"""
import sys,time,json,hashlib,resource
from pathlib import Path
from fractions import Fraction as F
from raw_lexical_odds import read_frames
from phase194_joint_local import read_local,read_jml
from phase190_structural_direct import features
from phase234_query_library import decode
from causal_join_emitter import View
from jml_field_mass import field_masses
from joint_query_fixed_head import Model,observation,fit
from predictive_state_operations import Work,ticks
from joint_latent_parse import Limits
from weak_answer_witness import Replay

def run(sec,records):
 t=time.perf_counter();inp='prontoqa_train_inputs.jsonl';ans='prontoqa_train_answers.jsonl';I,Y=read_frames(inp,ans);X=tuple((r['source'],r['query'])for r in I);qc=Path('phase234_causal_query_library.private.bin').read_bytes();old,bank,G,D,w=decode(qc);jml,(S,key,n,rows,B)=read_local(old);pp,g,M=read_jml(jml);A=B.answers;assert G.wire()==M.G.wire();N=len(X);bits=24;scale=1<<bits;Q=tuple(field_masses(X,pp,F(*g),Path('phase170_ppm_byte.private.bin').read_bytes(),Path('phase192_structured_local_ratio.private.bin').read_bytes(),trusted=True,select=(1,)));W=Work(sys.maxsize,records,sec);L=Limits(sys.maxsize,records,sec);obs=[];meta=[];source=hashlib.sha256(Path(inp).read_bytes()+Path(ans).read_bytes()).hexdigest();oldtok=hashlib.sha256(qc).hexdigest();NLL=0;M0=Model(qc,A)
 for (s,q),y,(_,j,bx) in zip(X,Y,Q):
  by=rows[int(features(S,s,q,W).get(key,0)>n)].prob(A,y);NLL+=ticks(1/by,bits)[1]
  with View(G,bank,((0,s),),1,L,cache_cells=records)as V:C=tuple(x.counts(V,q)[:2]for x in D)
  obs.append(observation(w,C,bx,(by,by),y));meta.append((C,bx,by))
 physical=len(qc)+NLL//(8*scale);calls=0
 def verify(cp):
  nonlocal calls
  calls+=1;M=Model.read(cp,A);assert M.query_cp==qc;L0=Limits(sys.maxsize,records,sec);a=b=0
  for (s,q),y,(C,bx,by) in zip(X,Y,meta):
   with View(M.G,M.bank,((0,s),),1,L0,cache_cells=records)as V:Z=tuple(x.counts(V,q)[:2]for x in M.recipes)
   assert Z==C and M.query_target(Z,bx)==M0.query_target(C,bx);lo,hi=M.target(Z,bx,(by,by),y,L0);a+=ticks(lo/by,bits)[0];b+=ticks(hi/by,bits)[1]
  return Replay(cp,source,oldtok,bits,N,(a,b),True)
 R=fit(qc,A,obs,bits,W,records,source,oldtok,verify,physical=physical)
 out=dict(scope='actual same-input JQG2 posterior branch conditional answer refinement vs strongest JDL1, source TRAIN all frames; not intrinsic latent reasoning; no TEST',frames=N,query_cp_bytes=len(qc),physical_cap=physical,baseline_answer_nll_upper=NLL/scale,complete_menu=R.complete_menu,upper_paid_bits=R.upper/scale,stats=R.stats,verified_replays=calls,winner=R.winner is not None)
 if R.winner is not None:
  z=R.winner;out.update(winner_bytes=len(z.cp),paid_answer_bits=[x/scale for x in z.paid]);Path('phase237_matched_query_answer.private.bin').write_bytes(z.cp)
 out.update(seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);return out
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase237_matched_query_answer.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
