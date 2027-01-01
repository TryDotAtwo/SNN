"""Actual TRAIN tied latent key map proposals driven jointly by raw
query and final RAW ANSWER contrast (no internal label). Perfect-answer
upper before real class-conditioned head. Full current JQG2/JDL1 code;
private candidate CP only. No TEST.
"""
import sys,time,json,hashlib,resource
from pathlib import Path
from fractions import Fraction as F
from raw_lexical_odds import read_frames,put
from phase244_latent_key_geometry import load,current
from phase247_latent_key_transform import wire,sig
from phase194_joint_local import read_local
from phase190_structural_direct import features
from phase233_causal_query_fit import fit_rate
from jml_field_mass import field_masses
from joint_latent_parse import Limits,Refused
from predictive_state_operations import Work,Refused as WorkRefused,ticks
from latent_join_keys import Problem,Feature,Panel,State
from latent_key_contrast import contrast,directions
from causal_join_emitter import View
from dynamic_clause_memory import Ref
from phase165_joint_raw_grammar import blob

def run(sec,records):
 t=time.perf_counter();inp='prontoqa_train_inputs.jsonl';ans='prontoqa_train_answers.jsonl';I,Y=read_frames(inp,ans);X=tuple((r['source'],r['query'])for r in I);base,bank,G,D,w,pp,g,src=load();old,_,_,_,_=__import__('phase234_query_library').decode(base);_,(S,key,n,rows,B)=read_local(old);A=B.answers;assert len(A)>=2
 F0=json.loads(Path('phase245_latent_key_stream.json').read_text());assert F0['complete'];f=min(F0['families'],key=lambda r:(len(set(r['features'])),-r['all_classes_raw_upper'],r['recipe'],r['features']));ids=tuple(f['features']);R=D[f['recipe']];P=Problem(G,bank,R,tuple(Feature(i,Ref.call(i,Ref.completed(0,1)))for i in ids));Q=tuple(field_masses(X,pp,F(*g),Path('phase170_ppm_byte.private.bin').read_bytes(),Path('phase192_structured_local_ratio.private.bin').read_bytes(),trusted=True,select=(1,)));bits=24;scale=1<<bits;W=Work(sys.maxsize,records,sec);L=Limits(sys.maxsize,records,sec);H=Panel(P,L,W,bits,hashlib.sha256(Path(inp).read_bytes()+Path(ans).read_bytes()).hexdigest(),hashlib.sha256(base).hexdigest());by=[];terms=[];NLL=0
 for (s,q),y,(_,j,bx)in zip(X,Y,Q):
  r=rows[int(features(S,s,q,W).get(key,0)>n)];by.append(r.prob(A,y));a=F(int(y==A[0]))-r.prob(A,A[0]);terms.append((a,a));NLL+=ticks(1/by[-1],bits)[1]
  with View(G,bank,((0,s),),1,L,cache_cells=records)as V:H.add(V,q,bx,current(V,D,w,q,bx),object())
 H.seal(len(X));alpha=F(*f['rate']);assert 0<alpha<1;state=State(H,alpha,fallback='current');cells=tuple(sorted(H.post));allcaps=H.all_class_upper(fallback='current')+NLL;seen=set();proposed=0;priced=0;screened=0;rate_excluded=0;retained=[];maxU=None;reason=None
 # Direct centered raw-answer gradient yields shared binary partition;
 # actual positive demand hyperedges supply further finite seeds.
 J=contrast(H,{},alpha,answer_terms=terms);seed={c for c,(l,h)in J['answer_gradient'].items()if l>0};maps= directions(H,alpha,seed,answer_terms=terms)
 def offers():
  yield from maps
  yield from state.births()
 try:
  for labels in offers():
   z=sig(labels,cells)
   if z in seen:continue
   seen.add(z);proposed+=1;O=[]
   for v in (labels,{c:1 for c in cells if not labels.get(c,0)}):
    K,x=P.materialize(v);cp=wire(base,G,bank,K,x,F(1,2));O.append((len(cp),v,K,x,cp))
   _,labels,K,x,cp=min(O,key=lambda z:z[0]);fee0=8*(len(cp)-len(base))*scale;priced+=1
   if fee0>allcaps:screened+=1;continue
   T=state.trial(labels);R0=state.ratios(T);changed={i:(n,h)for i,_,n,h,_ in T.changed};R1=[]
   for i,((l,h),b)in enumerate(zip(R0,by)):
    n,hits=changed.get(i,state.nh[i]);u=F(1)if not n else h/b;R1.append((u,u))
   U=sum(ticks(max(F(1),u),bits)[1]for l,u in R1)-fee0;maxU=U if maxU is None else max(maxU,U)
   if U<=0:screened+=1;continue
   z=fit_rate(R1,bits);v=min(a[3]for a in z)-fee0
   if v<=0:rate_excluded+=1;continue
   r=max(z,key=lambda a:a[1])[0];retained.append((v,wire(base,G,bank,K,x,r)))
   if proposed%100==0:print('joint map offers',proposed,screened,rate_excluded,len(retained),flush=True)
 except (Refused,WorkRefused,MemoryError,RecursionError)as e:reason=str(e)
 # Candidate code encodes actual classifier, not raw per-frame labels;
 # keep complete source proposals private for exact joint head fitting.
 if retained:
  C=sorted(retained,key=lambda z:-z[0]);p=b'JKB1'+blob(hashlib.sha256(base).digest())+put(len(C))
  for v,cp in C:p+=put(v)+blob(cp)
  Path('phase248_joint_key_candidates.private.bin').write_bytes(p)
 out=dict(scope='actual TRAIN one same-map latent key family; raw final-answer centered contrast + observed demand births; perfect-answer all-rate upper before real class head; no accuracy claim/TEST',frames=len(X),recipe=f['recipe'],features=list(ids),raw_key_cells=len(cells),raw_answer_seed_cells=len(seed),proposed=proposed,priced=priced,upper_excluded=screened,rate_excluded=rate_excluded,retained_for_real_joint_head=len(retained),max_retained_perfect_answer_paid_upper=None if not retained else max(v for v,cp in retained)/scale,max_raw_optimistic_paid_upper=None if maxU is None else maxU/scale,complete=reason is None,reason=reason,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);state.close();H.close();return out
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase248_joint_key_contrast.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
