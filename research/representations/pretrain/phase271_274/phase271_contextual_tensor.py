"""Actual source-born contextual operations, proper joint full physical CP.
Select next donor feature scope by previously measured upper, not a
target-address special case. Evaluate only complete physical offers.
"""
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
from predictive_state_operations import Work,Refused as WRef,ticks
from causal_join_emitter import View
from context_key_graph import GraphSet,Port,ContextProblem,ContextPanel
from context_key_pilot import schema_from_recipes
from context_key_program import Builder
from context_key_demand import evidence,source_maps,PartitionScreen
from context_key_acquire import color_id
from context_key_birth import Chart
from context_state_learning import progressive,StatePanel,class_offers
from context_compatibility import Bank,Model as WModel
from context_compatibility_fit import Chart as WChart,Birth,weight_offers,fit as wfit,compile_axes,arbitrary_tensor_upper,tensor_frame_upper
from context_key_pilot import shared_mixture_upper
from contextual_joint_codec import build as shared_build,read as shared_read
from types import SimpleNamespace
from context_key_acquire import fit
from contextual_join_recipe import Keys,ContextRecipe
from contextual_joint_model import Model
from latent_join_keys import Problem,Feature
from dynamic_clause_memory import Ref
from joint_key_head import Point,REFUSALS
from weak_answer_witness import Replay

def run(sec,records):
 t=time.perf_counter();inp=Path('prontoqa_train_inputs.jsonl');I,Y=read_frames(str(inp),'prontoqa_train_answers.jsonl');X=tuple((r['source'],r['query'])for r in I);base,bank,G,D,w,pp,g,src=load();old,*_=decode(base);_,(S0,key,n0,rows,B0)=read_local(old)
 bits=24;Z=1<<bits;L=Limits(sys.maxsize,records,sec);W=Work(sys.maxsize,records,sec);source=hashlib.sha256(inp.read_bytes()).hexdigest();oldtok=hashlib.sha256(base).hexdigest();routes=sorted({a.route for r in D for a in r.atoms});S=schema_from_recipes(G,bank,D,extra=tuple((r,tuple(Port(Ref.call(i,Ref.completed(0,1)))for i in src))for r in routes))
 G0=GraphSet(S,L,W,source);geom=None;reason=None;out=[];chain=[];desired_stats=[];all_state_bound=None;best=None;proposed=0;unique=set();complete=False;refused=0;deferred=0;contexts=0;cap=len(base)+int(json.load(open('phase264_contextual_stable.json'))['upper']['upper_bits']//8)
 # Prior static free upper is only an ordering signal, never a bound on contextual maps.
 F0=sorted(json.load(open('phase250_merged_all_class_joint_bound.json'))['families'],key=lambda a:-a['perfect_joint_all_class_paid_upper'])[:1]
 Q=tuple(field_masses(X,pp,F(*g),Path('phase170_ppm_byte.private.bin').read_bytes(),Path('phase192_structured_local_ratio.private.bin').read_bytes(),trusted=True,select=(1,)));Bx=tuple(q[2]for q in Q);Cur=[];By=[]
 def verify(cp):
  M=WModel.read(cp);a=b=0;n=0
  for (s,q),y,bx,cur,by in zip(X,Y,Bx,Cur,By):
   with View(G,bank,((0,s),),1,L,cache_cells=records)as V:
    J,_=M.ratio(V,q,y,bx,cur,by[0],W=W,cache_cells=records)
   a+=ticks(J[0],bits)[0];b+=ticks(J[1],bits)[1];n+=1
  return Replay(cp,source,oldtok,bits,n,(a,b))
 try:
  for i,((s,q),y,bx) in enumerate(zip(X,Y,Bx)):
   By.append((b:=rows[int(features(S0,s,q,W).get(key,0)>n0)].prob(B0.answers,y),b))
   with View(G,bank,((0,s),),1,L,cache_cells=records)as V:
    G0.add(V,i);Cur.append(current(V,D,w,q,bx))
  G0.seal(len(X));C=G0.refine(retain_history=True);geom=G0.aggregate(C)
  if not C.stable or not C.history:raise Refused('actual stable graph provenance not admitted')
  for family in F0:
   k=family['recipe'];ids=tuple(family['features']);P0=Problem(G,bank,D[k],tuple(Feature(i,Ref.call(i,Ref.completed(0,1)))for i in ids));P=ContextPanel(ContextProblem(P0,G0),G0,C,bits,oldtok)
   try:
    for i,((s,q),bx,cur) in enumerate(zip(X,Bx,Cur)):
     with View(G,bank,((0,s),),1,L,cache_cells=records)as V:P.add(V,q,bx,cur,i)
    P.seal(len(X));contexts+=1;init=F(1,2);E=evidence(P,B0.answers,Y,By,init);D0=source_maps(P,E,len(B0.answers),init,refine=True);R=ContextRecipe.from_problem(P.P)
    # Fully stable analysis-cell tensor oracle, zero fee. This is
    # representational upper with event-specific W, no actual CP.
    def oracle_rows():
     for f,by in zip(P.frames,By):
      _,u,ok=tensor_frame_upper(f,L,W);yield f.count,(F(1),max(f.old[1]/f.current[0],u/(f.current[0]*by[0])))
    A0=shared_mixture_upper(oracle_rows(),bits,W,L,fee_floor=0,required=0,expected_frames=len(P.frames),complete=True);all_state_bound=A0.upper/Z
    print('stable arbitrary tensor oracle',all_state_bound,flush=True)
    if A0.upper<=0:continue
    S1=PartitionScreen(P,By,init)
    try:
     desired=[]
     for m,kind in D0:
      labels={g:{}for g in P.P.groups}
      for g,w0 in P.post:labels[g][color_id(w0)]=m.get((g,w0),0)
      H=S1.screen(SimpleNamespace(labels=labels),0,0,owner_certified=True)
      desired_stats.append(dict(kind=kind,zero_fee_upper=H.upper/Z))
      if H.upper>0:desired.append((H.upper,labels,kind))
     if not desired:continue
     _,labels,kind=max(desired,key=lambda x:x[0])
     # Previous actual linked state run gives largest low-cost
     # increase at the earliest >baseline plateau; reuse that
     # evidence ordering, not a theorem about future states.
     prev=json.load(open('phase268_linked_context_state.json'))['chain'];order=max(prev,key=lambda x:(x['raw_all_map_upper']-8*x['program_bytes'],-x['depth']))['depth']
     for St,st in progressive(P,Builder,labels,physical=cap-len(base)):
      if st['depth']!=order:continue
      with Chart(P,St,Builder)as ch:
       with StatePanel(P,ch)as Q0:
        K=Keys(St.program,St.groups)
        with WChart(Q0,K,R,B0.answers,Y,By)as C0:
         U,g=arbitrary_tensor_upper(C0,fee_floor=0,required=0);chain.append(dict(depth=st['depth'],state_classes=st['state_classes'],program_bytes=st['wire_bytes'],raw_all_tensor_upper=U.upper/Z,stats=g))
         print('actual learned state arbitrary W upper',chain[-1],flush=True)
         if U.upper<=0:break
         physical=min(cap,len(base)+U.upper//(8*Z));B=Bank.neutral(C0.arity);offers=[]
         with Birth(C0,B,init)as J:
          for d in J.directions():
           for B1 in weight_offers(C0,B,init,d):
            M=compile_axes(WModel(base,K,R,B1,init),Builder,L);cp=M.wire()
            if cp in unique:continue
            unique.add(cp);proposed+=1
            if len(cp)>physical:deferred+=1;continue
            # A future head/code edit may drop terms; use safe zero fee
            # for free-likelihood upper, physically price every offer.
            T=C0.upper(B1,fee_floor=0,required=0)
            if T.upper<=0:continue
            V0=C0.score(B1,init);fee=8*(len(cp)-len(base))*Z
            offers.append((V0['joint'][0]-fee,T.upper,B1,len(cp)))
         offers.sort(key=lambda x:(-x[0],-x[1],x[3]))
         for lower,U0,B1,n in offers:
          if U0<=(best['paid'][0]if best else 0):continue
          H=wfit(C0,B1,init,base,fee_floor=0,required=(best['paid'][0]if best else 0),physical=physical,verify=verify,materialize=lambda M:compile_axes(M,Builder,L))
          out.append(dict(depth=st['depth'],terms=len(B1.terms),candidate_cp_bytes=n,free_upper_bits=H['upper']/Z,offers=len(H['offers']),best_paid_bits=H['offers'][0].paid[0]/Z if H['offers'] else None,verified=H['verified'] is not None,reason=H.get('reason')))
          if H['verified'] is not None:best=H['verified'];Path('phase271_contextual_tensor_winner.private.bin').write_bytes(best['cp'])
          print('weighted compatibility offer',len(out),out[-1],flush=True)
      break
    finally:S1.close()
   finally:P.close()
  complete=bool(chain) and refused==0 and all(v["reason"] is None for v in out)
 except REFUSALS as ex:reason=str(ex)
 finally:G0.close()
 return dict(scope='actual TRAIN arbitrary typed compatibility, stable source oracle + one learned state selected by price/previous source geometry, full JCT1 physical pricing, not all-family claim',geometry=geom,all_state_zero_fee_upper=all_state_bound,desired_stats=desired_stats,chain=chain,ctx_families=contexts,proposed=proposed,priced=len(out),refused=refused,deferred_initial_code=deferred,complete=complete,reason=reason,winner=best is not None,best_paid_bits=[v/Z for v in best['paid']]if best else None,offers=out,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase271_contextual_tensor.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items()if k!='offers'}))
