"""Actual source-only latent key operation learning from query demand.
Select simplest maximal-bound family by actual source geometry, not a
target answer. Learn compositional shared transformations; exact full
source partition, physical code, matched current direct input and replay.
Finite prototype, not global all-map or all-family claim.
"""
import sys,time,json,base64,hashlib,resource,math
from pathlib import Path
from fractions import Fraction as F
from phase244_latent_key_geometry import load,current
from phase234_query_library import decode as decode_base
from phase233_causal_query_fit import fit_rate,score
from jml_field_mass import field_masses
from joint_latent_parse import Limits,Refused
from predictive_state_operations import Work,Refused as WorkRefused,ticks
from latent_join_keys import Problem,Feature,Panel,State
from latent_key_transforms import Catalog,Evaluator
from causal_join_emitter import View,Recipe
from dynamic_clause_memory import Ref
from learned_span_operations import SpanBank,Operation
from causal_native_package import Reader,finish
from phase165_joint_raw_grammar import blob
from raw_lexical_odds import put,read_frames
from phase194_joint_local import read_local
from phase190_structural_direct import features
from joint_key_head import Panel as JointPanel,Fit as JointFit,Model as JointModel,from_state,physical_key_map
from joint_key_em import em_upper
from latent_key_automaton import DFA,Chart,candidate as automaton_candidate
from latent_key_contrast import contrast,directions
from phase234_query_library import wire as wire_query
from weak_answer_witness import Replay

def wire(base,G,old,bank,x,rate):
 assert 0<rate<1 and bank.ops[:len(old.ops)]==old.ops and bank.routes==old.routes
 E=bank.ops[len(old.ops):];return b'JQK1'+blob(base)+put(len(E))+b''.join(blob(o.wire())for o in E)+blob(x.wire(G))+put(rate.numerator)+put(rate.denominator)
def decode(z):
 R=Reader(z);assert R.raw(4)==b'JQK1';base=R.blob();old,K,G,D,w=decode_base(base);E=[]
 for _ in range(R.uint()):
  b=R.blob();r=Reader(b);o=Operation.read(r);finish(r,o.wire());E.append(o)
 B=SpanBank(G,K.ops+tuple(E),K.routes);b=R.blob();r=Reader(b);x=Recipe.read(r,G);finish(r,x.wire(G));a=F(R.uint(),R.uint());finish(R,wire(base,G,K,B,x,a));return base,B,G,x,a,D,w

def sig(labels,cells):
 D={};A=[]
 for c in cells:
  z=labels.get(c,0);A.append(D.setdefault(z,len(D)))
 return tuple(A)

def run(sec,records):
 t=time.perf_counter();inp=Path('prontoqa_train_inputs.jsonl');I,Y=read_frames(str(inp),'prontoqa_train_answers.jsonl');X=tuple((r['source'],r['query'])for r in I);base,bank,G,D,w,pp,g,src=load();A=json.loads(Path('phase245_latent_key_stream.json').read_text());assert A['complete'];A1=json.loads(Path('phase250_merged_all_class_joint_bound.json').read_text());assert A1['complete'];B1=[x for x in A1['families']if x['perfect_joint_all_class_paid_upper']>0];assert B1;p0=json.loads(Path('phase249_joint_structural_bound.json').read_text());f1=next((x for x in B1 if x['recipe']==p0['recipe']and x['features']==p0['features']),None);f1=min(B1,key=lambda r:(len(set(r['features'])),-r['perfect_joint_all_class_paid_upper'],r['recipe'],r['features']))if f1 is None else f1;f=next(x for x in A['families']if x['recipe']==f1['recipe']and x['features']==f1['features']);ids=tuple(f['features']);R=D[f['recipe']];F0=tuple(Feature(i,Ref.call(i,Ref.completed(0,1)))for i in ids);P=Problem(G,bank,R,F0);Q=tuple(field_masses(X,pp,F(*g),Path('phase170_ppm_byte.private.bin').read_bytes(),Path('phase192_structured_local_ratio.private.bin').read_bytes(),trusted=True,select=(1,)));bits=24;S=1<<bits;W=Work(sys.maxsize,records,sec);L=Limits(sys.maxsize,records,sec);H=Panel(P,L,W,bits,hashlib.sha256(inp.read_bytes()).hexdigest(),hashlib.sha256(base).hexdigest());frames=0;reason=None;old,K0,G0,D0,w0=decode_base(base);_,(S0,key,n0,rows,B0)=read_local(old);answers=B0.answers;by=[];terms=[]
 for (s,q),y,(_,j,bx) in zip(X,Y,Q):
  r0=rows[int(features(S0,s,q,W).get(key,0)>n0)];by.append(r0.prob(answers,y));a=F(int(y==answers[0]))-r0.prob(answers,answers[0]);terms.append((a,a))
  with View(G,bank,((0,s),),1,L,cache_cells=records)as V:H.add(V,q,bx,current(V,D,w,q,bx),object())
  frames+=1
 H.seal(len(X));state=State(H,F(*f['rate']),fallback='original');cells=tuple(sorted(H.post));assert len(P.groups)==1;group=P.groups[0];chart=Chart(cells,DFA.constant(),L,W);J0=contrast(H,{},F(*f['rate']),answer_terms=terms);seed={c for c,(l,h)in J0['answer_gradient'].items()if l>0};D0=tuple(directions(H,F(*f['rate']),seed,answer_terms=terms));B={};seen=set();nprop=0;reason=None
 try:
  for desired in D0:
   for model in chart.terminal_offers(desired,gradient=J0['answer_gradient']):
    if model in seen:continue
    seen.add(model);T,J,o=automaton_candidate(chart,state,model);labels=state.mapping(J);K,x=P.materialize(labels,offers={group:o});km=physical_key_map(H,labels,{group:o});k=sig(labels,cells);cp=wire_query(old,K,G,D+(x,),w+(1,));oldB=B.get(k)
    if oldB is None or (len(cp),sum(len(v)for v in km.values()))<(oldB[0],sum(len(v)for v in oldB[4].values())):B[k]=(len(cp),labels,K,x,km)
    nprop+=1
 except (Refused,WorkRefused,MemoryError,RecursionError)as e:reason=str(e)
 chart.close();out=dict(scope='actual TRAIN learned finite automaton operation births from raw answer contrast and exact all-use source transitions, merged JQH1 joint proper source law; finite initial proposals only, no TEST',recipe=f['recipe'],features=list(ids),frames=frames,raw_key_cells=len(cells),desired_maps=len(D0),automaton_proposals=nprop,source_partitions=len(B),acquisition_complete=reason is None,acquisition_reason=reason);print('automaton partitions',nprop,len(B),flush=True);done=0;screened=0;retained=0;maxupper=None;reason=None;best=None;verify_calls=0;NLL=sum(ticks(1/(f.current[0]*p),bits)[1]for f,p in zip(H.frames,by));physical=len(base)+NLL//(8*S);source=hashlib.sha256(inp.read_bytes()+Path('prontoqa_train_answers.jsonl').read_bytes()).hexdigest();oldtok=hashlib.sha256(base).hexdigest();replayed={}
 def verify(cp):
  nonlocal verify_calls
  verify_calls+=1;M=JointModel.read(cp,answers);L0=Limits(sys.maxsize,records,sec);a=b=c=d=0
  for (s,q),y,(_,j,bx),p,ff in zip(X,Y,Q,by,H.frames):
   with View(M.G,M.bank,((0,s),),1,L0,cache_cells=records)as V:
    z=M.target(V,q,y,bx,(p,p));cur=current(V,D,w,q,bx);assert cur==ff.current
   a+=ticks(z['joint'][0]/(cur[1]*p),bits)[0];b+=ticks(z['joint'][1]/(cur[0]*p),bits)[1];c+=ticks(z['answer'][0]/p,bits)[0];d+=ticks(z['answer'][1]/p,bits)[1]
  replayed[cp]=(c,d,len(M.detached()));return Replay(cp,source,oldtok,bits,len(X),(a,b),True)
 try:
  for k,(n,labels,K,x,km) in sorted(B.items(),key=lambda a:a[1][0]):
   T=state.trial(labels);P0=JointPanel(from_state(state,T,answers,Y,tuple((b,b)for b in by),key_map=km),answers,bits,L,W,source,oldtok);fee0=8*(n-len(base))*S
   try:
    req=0 if best is None else best.paid[0];dt=(t+sec-time.perf_counter())/(2*(len(B)-done))
    if dt<=0:raise Refused('remaining source proposal time')
    E0=em_upper(P0,F(*f['rate']),fee_floor=fee0,required=req,seconds=dt);U=E0.gradient.upper-fee0
    maxupper=U if maxupper is None else max(maxupper,U);done+=1
    if U<=req:screened+=1;continue
    retained+=1;keyvar=set.intersection(*(set(v for r,v in a.columns)for a in x.atoms));assert len(keyvar)==1;F0=JointFit(base,K,x,next(iter(keyvar)),P0,req,verify,fee0,physical)
    points=set(E0.offers)
    for point in E0.offers:
     # Actual EM full row and detached query are physical proposals.
     # Sparse row selection is only a candidate heuristic: exact full
     # score/code and independent replay are authority, no exclusion.
     points.add(P0.point(point.rate))
     if point.rows:
      priority={}
      for fr in P0.rows:
       if not fr.n:continue
       for c,hc in fr.classes:
        v=point.row(c,P0.K);z=v[0]+v[fr.target+1]/fr.old_answer[1]-point.rate
        if z>0:priority[c]=priority.get(c,0.)+math.log2(1+float(F(hc,fr.n)*z/(fr.current[1]*(1-point.rate))))
      R=tuple((c,v)for c,v in point.rows if priority.get(c,0.)>8*len(blob(c)));points.add(P0.point(point.rate,R))
    bestp=None
    for point in points:
     if not 0<point.rate<1:continue
     try:cp=F0.build(point)
     except (Refused,ValueError):continue
     if len(cp)>physical:continue
     q=P0.score(point);fee=8*(len(cp)-len(base))*S;paid=q['joint'][0]-fee
     if bestp is None or paid>bestp[0]:bestp=(paid,point)
    if bestp is not None and bestp[0]>req:
     F0.price(bestp[1])
     if F0.winner is not None and (best is None or F0.winner.paid[0]>best.paid[0]):best=F0.winner
   finally:P0.close()
   if done%10==0:print('joint head partitions',done,screened,retained,flush=True)
 except (Refused,WorkRefused,MemoryError,RecursionError)as e:reason=str(e)
 out.update(fitted_partitions=done,em_all_rate_excluded=screened,unresolved_or_open=retained,fit_complete=done==len(B)and reason is None,fit_reason=reason,max_joint_paid_upper_bits=None if maxupper is None else maxupper/S,verified_replays=verify_calls,winner=best is not None)
 if best is not None:
  c,d,m=replayed[best.cp];Path('phase256_automaton_key.private.bin').write_bytes(best.cp);out.update(best_bytes=len(best.cp),best_joint_paid_bits=[u/S for u in best.paid],same_input_answer_raw_bits=[c/S,d/S],same_input_answer_paid_bits=[c/S-8*(len(best.cp)-m),d/S-8*(len(best.cp)-m)])
 state.close();H.close();out.update(seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);return out
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase256_automaton_key_fit.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
