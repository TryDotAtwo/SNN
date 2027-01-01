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
 G0=GraphSet(S,L,W,source);geom=None;reason=None;out=[];chain=[];desired_stats=[];best=None;proposed=0;unique=set();complete=False;refused=0;contexts=0;cap=len(base)+int(json.load(open('phase264_contextual_stable.json'))['upper']['upper_bits']//8)
 # Prior static free upper is only an ordering signal, never a bound on contextual maps.
 F0=sorted(json.load(open('phase250_merged_all_class_joint_bound.json'))['families'],key=lambda a:-a['perfect_joint_all_class_paid_upper'])[:1]
 Q=tuple(field_masses(X,pp,F(*g),Path('phase170_ppm_byte.private.bin').read_bytes(),Path('phase192_structured_local_ratio.private.bin').read_bytes(),trusted=True,select=(1,)));Bx=tuple(q[2]for q in Q);Cur=[];By=[]
 def verify(cp):
  M=shared_read(cp);a=b=0;n=0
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
    S0=PartitionScreen(P,By,init)
    try:
     desired=[]
     for m,kind in D0:
      labels={g:{}for g in P.P.groups}
      for g,w0 in P.post:labels[g][color_id(w0)]=m.get((g,w0),0)
      H=S0.screen(SimpleNamespace(labels=labels),0,0,owner_certified=True)
      desired_stats.append(dict(kind=kind,zero_fee_upper=H.upper/Z))
      if H.upper>0:desired.append((H.upper,labels,kind))
     if not desired:continue
     # Next development investment is the highest still-open source
     # oracle; this is a proposal ordering, not family exclusion.
     _,labels,kind=max(desired,key=lambda x:x[0])
     for St,st in progressive(P,Builder,labels,physical=cap-len(base)):
      with Chart(P,St,Builder)as ch:
       with StatePanel(P,ch)as Q0:
        U=Q0.upper(By,fee_floor=0,required=0)
        chain.append(dict(depth=st['depth'],residual=float(st['residual']),state_classes=st['state_classes'],program_bytes=st['wire_bytes'],raw_all_map_upper=U.upper/Z))
        print('linked state',chain[-1],flush=True)
        if U.upper<=0:continue
        for O in class_offers(Q0,B0.answers,Y,By,init,refine=True,price=lambda x:len(shared_build(base,Keys(x.program,x.groups),R,Point(init,())))):
         K=Keys(O.program,O.groups);build=lambda p:shared_build(base,K,R,p);ck=build(Point(init,()));floor=8*(len(ck)-len(base))*Z
         if ck in unique:continue
         unique.add(ck);proposed+=1
         if len(ck)>cap:continue
         V0=S0.screen(O,floor,best['paid'][0]if best else 0,owner_certified=True)
         if V0.excluded:
          out.append(dict(depth=st['depth'],cp_min_bytes=len(ck),upper_bits=V0.paid_upper/Z,route='perfect answer partition screen',offers=0,verified=False,reason=None));continue
         try:
          H=fit(P,{g:O.program for g,_ in O.groups},B0.answers,Y,By,init,base_bytes=len(base),build=build,fee_floor=floor,physical=cap,outputs=dict(O.groups),required=(best['paid'][0]if best else 0),verify=verify)
          out.append(dict(depth=st['depth'],cp_min_bytes=len(ck),classes=H.gauge.distinct,upper_bits=H.all_rate_upper/Z,offers=len(H.offers),best_paid_bits=(H.offers[0].paid[0]/Z if H.offers else None),verified=H.verified is not None,reason=H.reason))
          if H.verified is not None:best=H.verified;Path('phase268_context_state_winner.private.bin').write_bytes(best['cp'])
          print('linked state offer',len(out),out[-1],flush=True)
         except REFUSALS as ex:refused+=1;reason=str(ex);W.charge(0)
    finally:S0.close()
   finally:P.close()
  complete=refused==0 and all(v["reason"] is None for v in out)
 except REFUSALS as ex:reason=str(ex)
 finally:G0.close()
 return dict(scope='actual TRAIN linked contextual internal states and separate learned readout, full shared physical JQC2 pricing, one source scope by prior ordering, no all-family claim',geometry=geom,desired_stats=desired_stats,chain=chain,ctx_families=contexts,proposed=proposed,priced=len(out),refused=refused,complete=complete,reason=reason,winner=best is not None,best_paid_bits=[v/Z for v in best['paid']]if best else None,offers=out,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase268_linked_context_state.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items()if k!='offers'}))
