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
from latent_partial_machine import Skeleton,infer
from phase234_query_library import wire as wire_query
from joint_key_head import Panel as JointPanel,physical_key_map,from_state
from joint_key_em import em_upper

def run(sec,records):
 t=time.perf_counter();inp='prontoqa_train_inputs.jsonl';ans='prontoqa_train_answers.jsonl';I,Y=read_frames(inp,ans);X=tuple((r['source'],r['query'])for r in I);base,bank,G,D,w,pp,g,src=load();old,_,_,_,_=__import__('phase234_query_library').decode(base);_,(S,key,n,rows,B)=read_local(old);A=B.answers;assert len(A)>=2
 F0=json.loads(Path('phase245_latent_key_stream.json').read_text());assert F0['complete'];f=min(F0['families'],key=lambda r:(len(set(r['features'])),-r['all_classes_raw_upper'],r['recipe'],r['features']));ids=tuple(f['features']);R=D[f['recipe']];P=Problem(G,bank,R,tuple(Feature(i,Ref.call(i,Ref.completed(0,1)))for i in ids));Q=tuple(field_masses(X,pp,F(*g),Path('phase170_ppm_byte.private.bin').read_bytes(),Path('phase192_structured_local_ratio.private.bin').read_bytes(),trusted=True,select=(1,)));bits=24;scale=1<<bits;W=Work(sys.maxsize,records,sec);L=Limits(sys.maxsize,records,sec);H=Panel(P,L,W,bits,hashlib.sha256(Path(inp).read_bytes()+Path(ans).read_bytes()).hexdigest(),hashlib.sha256(base).hexdigest());by=[];terms=[];NLL=0
 for (s,q),y,(_,j,bx)in zip(X,Y,Q):
  r=rows[int(features(S,s,q,W).get(key,0)>n)];by.append(r.prob(A,y));a=F(int(y==A[0]))-r.prob(A,A[0]);terms.append((a,a));NLL+=ticks(1/by[-1],bits)[1]
  with View(G,bank,((0,s),),1,L,cache_cells=records)as V:H.add(V,q,bx,current(V,D,w,q,bx),object())
 H.seal(len(X));alpha=F(*f['rate']);state=State(H,alpha,fallback='original');cells=tuple(sorted(H.post));assert len(P.groups)==1;group=P.groups[0];sk=Skeleton(cells,L,W);J0=contrast(H,{},alpha,answer_terms=terms);seed={c for c,(l,h)in J0['answer_gradient'].items()if l>0};maps=directions(H,alpha,seed,answer_terms=terms)
 def offers():yield from maps;yield from state.births()
 expected=json.loads(Path('phase248_joint_key_contrast.json').read_text())['proposed'];minimum=8*(len(wire_query(old,bank,G,D+(P.direct(),),w+(1,)))-len(base))*scale;seen=set();proposed=preexcluded=rateexcluded=inferred=codeexcluded=emexcluded=0;retained=[];reason=None;best=None;Umax=None;bytes0=[]
 try:
  for labels in offers():
   k=sig(labels,cells)
   if k in seen:continue
   seen.add(k);proposed+=1;T=state.trial(labels);R0=state.ratios(T);C={i:(n,h)for i,_,n,h,_ in T.changed};R1=[]
   for i,((l,h),b)in enumerate(zip(R0,by)):
    n,hits=C.get(i,state.nh[i]);u=h if not n else h/b;R1.append((u,u))
   U=sum(ticks(max(F(1),h),bits)[1]for l,h in R1)
   if U<=minimum:preexcluded+=1;continue
   U=min(a[3]for a in fit_rate(R1,bits))
   if U<=minimum:rateexcluded+=1;continue
   R=infer(sk,labels,policy='first');inferred+=1;o=R.operation;K,x=P.materialize(labels,offers={group:o});km=physical_key_map(H,labels,{group:o});cp=wire_query(old,K,G,D+(x,),w+(1,));fee=8*(len(cp)-len(base))*scale;bytes0.append(len(o.wire()))
   if U<=fee:codeexcluded+=1;continue
   P0=JointPanel(from_state(state,T,A,Y,tuple((b,b)for b in by),key_map=km),A,bits,L,W,hashlib.sha256(Path(inp).read_bytes()+Path(ans).read_bytes()).hexdigest(),hashlib.sha256(base).hexdigest())
   try:
    # Exact free class head tangent, numerical EM only reference. No
    # exhaustive partial DFA or physical head search claim.
    dt=(t+sec-time.perf_counter())/(2*max(1,expected-proposed+1))
    if dt<=0:raise Refused('remaining source rate proof budget')
    E=em_upper(P0,alpha,fee_floor=fee,required=0,seconds=dt);u=E.gradient.upper-fee;Umax=u if Umax is None else max(Umax,u)
    if u<=0:emexcluded+=1;continue
    retained.append((u,K,x,km,labels))
   finally:P0.close()
   if proposed%25==0:print('partial machines',proposed,inferred,len(retained),flush=True)
 except (Refused,WorkRefused,MemoryError,RecursionError)as e:reason=str(e)
 if retained:
  q=b'JKB1'+blob(hashlib.sha256(base).digest())+put(len(retained))
  for u,K,x,km,labels in sorted(retained,key=lambda a:-a[0]):q+=put(u)+blob(wire(base,G,bank,K,x,alpha))
  Path('phase258_partial_machine_candidates.private.bin').write_bytes(q)
 out=dict(scope='actual TRAIN binary source contrast/demand maps, general partial Moore state congruence inference source-consistent operation proposal, merged-latent ideal then exact class-head upper; finite map/program candidates only, no TEST',frames=len(X),proposed_maps=proposed,perfect_raw_excluded=preexcluded,perfect_rate_excluded=rateexcluded,partial_machine_inferred=inferred,actual_code_excluded=codeexcluded,em_excluded=emexcluded,retained=len(retained),physical_operation_bytes_range=None if not bytes0 else [min(bytes0),max(bytes0)],max_actual_open_upper=None if Umax is None else Umax/scale,complete=reason is None,reason=reason,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);sk.close();state.close();H.close();return out
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase258_partial_machine_bound.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
