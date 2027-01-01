"""Actual same accepted JQG2 raw INPUT marginal, universal causal
prequential raw value-conditioned direct answer controls. Shared KT
class rows, optional neutral/adaptive code bit. No new input model,
no class map teacher or TEST. All source answer labels are observed
chronologically only; no per-class literal parameter fitting.
"""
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
from predictive_state_operations import Work,ticks
from causal_join_emitter import View
from joint_key_head import class_counts
from universal_class_head import Attachment,Model,Head,CLASS,GLOBAL,route

def run(sec,records):
 t=time.perf_counter();inp='prontoqa_train_inputs.jsonl';ans='prontoqa_train_answers.jsonl';I,Y=read_frames(inp,ans);X=tuple((r['source'],r['query'])for r in I);base,bank,G,D,w,pp,g,src=load();old,_,_,_,_=decode(base);_,(S0,key,n0,rows,B)=read_local(old);answers=B.answers;J={a:i for i,a in enumerate(answers)};Q=tuple(field_masses(X,pp,F(*g),Path('phase170_ppm_byte.private.bin').read_bytes(),Path('phase192_structured_local_ratio.private.bin').read_bytes(),trusted=True,select=(1,)));L=Limits(sys.maxsize,records,sec);W=Work(sys.maxsize,records,sec);cfg=tuple((k,v,CLASS)for k,r in enumerate(D)for v in sorted(set(r.render.variables)))+tuple((k,r.render.variables[0],GLOBAL)for k,r in enumerate(D));P=[[]for _ in cfg];by=[];n=0;T=sum(w)
 for (s,q),y,(_,j,bx) in zip(X,Y,Q):
  b=rows[int(features(S0,s,q,W).get(key,0)>n0)].prob(answers,y);by.append(b)
  with View(G,bank,((0,s),),1,L,cache_cells=records)as V:
   C=tuple(r.counts(V,q)[:2]for r in D);K={}
   for i,(k,v,mode) in enumerate(cfg):
    c=w[0];a=F(0);classes=()
    for j0,(N,H)in enumerate(C):
     if not N:c+=w[j0+1];continue
     if j0!=k:a+=w[j0+1]*F(H,N);continue
     if (k,v)not in K:K[k,v]=class_counts(D[k],V,q,v)
     N0,H0=K[k,v];assert N0==N and sum(z for _,z in H0)==H;classes=tuple(((0,z),F(w[j0+1]*h,N*T))for z,h in H0)
    o=((c*bx[0]+a)/T,(c*bx[1]+a)/T);P[i].append((o,classes,J[y],b))
  n+=1
 assert n==len(X);out=[];bits=24;scale=1<<bits;reference=hashlib.sha256(old).digest();best=None
 # Complete scope components of actual latent class hit sets; exact
 # product of independent source likelihood factors. Global optional
 # neutral/adaptive bit is mixed ONCE over full adaptive evidence.
 for i,(k,v,mode)in enumerate(cfg):
  M0=Model(base,answers,(Attachment(k,v,0),),mode=mode,optional=True);M=Model.read(M0.wire(),answers);fee=8*(len(M.wire())-len(base));row=dict(recipe=k,variable=v,mode='CLASS'if mode==CLASS else'GLOBAL',initial_bytes=len(M.wire()))
  if mode==GLOBAL:
   d=json.loads(Path('phase237_matched_query_answer.json').read_text());assert d['complete_menu'];rawU=d['upper_paid_bits']+8*(3+min(4,1+len(answers)))
   if rawU<fee:row.update(complete=True,certified_static_global_upper_bits=rawU-fee,reason='fixed-parameter free upper also bounds proper Bayesian mixture');out.append(row);continue
  parent={};scopes=[]
  def find(x):
   parent.setdefault(x,x)
   while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
   return x
  for z in P[i]:
   keys=tuple(k for k,v in route(mode,z[1]));scopes.append(keys)
   if keys:
    r=find(keys[0])
    for k in keys[1:]:parent[find(k)]=r
  C0={};empty=0
  for j,keys in enumerate(scopes):
   if not keys:empty+=1;continue
   C0.setdefault(find(keys[0]),[]).append(j)
  remaining=t+sec-time.perf_counter()
  if remaining<=0:break
  L0=Limits(sys.maxsize,records,remaining);A0=Model.read(Model(base,answers,M.attachments,mode=mode,optional=False).wire(),answers);lo=hi=0;done=empty;components_done=0;statebytes=0;stateok=True;reason=None
  try:
   for J0 in C0.values():
    H=Head(A0,L0,reference)
    try:
     for j in J0:
      o,C,y,b=P[i][j];z=H.stage(H.weights(o,C),y,(b,b));a=ticks(z.evidence[0],bits)[0];d=ticks(z.evidence[1],bits)[1];H.commit(z);lo+=a;hi+=d;done+=1
     try:statebytes+=len(H.wire_state())
     except (Refused,MemoryError,ValueError):stateok=False
     components_done+=1
    finally:H.close()
  except (Refused,MemoryError,RecursionError)as e:reason=str(e)
  # log2((1+exp2(L))/2) is bounded by max(0,L)-1 and max(0,L),
  # rigorous one-bit neutral/adaptive prefix mixture regret.
  low=max(0,lo)/scale-1;high=max(0,hi)/scale
  row.update(frames=done,complete=done==len(X)and reason is None,reason=reason,components=len(C0),largest_component=max(map(len,C0.values()),default=0),components_done=components_done,adaptive_raw_answer_gain_bits=[lo/scale,hi/scale],optional_raw_answer_gain_bits=[low,high],paid_initial_bits=[low-fee,high-fee],sum_component_state_bytes=statebytes if stateok else None);out.append(row);print('universal components',row,flush=True)
  if row['complete']and low-fee>0 and (best is None or low-fee>best[0]):best=(low-fee,M.wire())
 if best:Path('phase259_universal_component.private.bin').write_bytes(best[1])
 return dict(scope='actual same-input universal direct value class head; exact independent class component whole evidence, optional global neutral/adaptive one-bit bound, state component bytes diagnostic, no TEST',frames=len(X),candidates=out,complete=len(out)==len(cfg)and all(r['complete']for r in out),winner=best is not None,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase259_universal_component_head.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
