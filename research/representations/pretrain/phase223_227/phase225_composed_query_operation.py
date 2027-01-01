"""Actual input-only cross-operation composed query binding.
Every compatible source composed value occurrence in a learned
query value; source-derived match, no answer. One exact all-use code step.
"""
import json,base64,time,resource,sys
from pathlib import Path
from collections import defaultdict,Counter
from phase194_joint_local import read_jml
from phase216_shared_binding_code import read_code,blocks
from phase219_query_binding_bank import read,cpwire,raw_ref,op_ref
from span_binding_acquire import Occurrence,position_offers
from learned_span_operations import Operation,Expr,SpanBank
from predictive_state_operations import Work,Refused

def run(sec,rec):
 t=time.perf_counter();W=Work(sys.maxsize,rec,sec);_,_,M=read_jml(Path('phase192_structured_local_local.private.bin').read_bytes());G=M.G;source=read_code(Path('phase217_shared_binding_bank.private.bin').read_bytes(),G);old=read(Path('phase219_query_binding_bank.private.bin').read_bytes(),G);bank=read(Path('phase224_composed_bank.private.bin').read_bytes(),G);assert tuple(bank.ops[:len(old.ops)])==old.ops;srcnew=len(bank.ops)-1;anchors={a for T in G.templates for a in T.anchors if a}|{G.tok.words[i]for i in G.query_delims};contexts=[];values=[];groups=[];frames=0;nbytes=0;reason=None
 try:
  for z in map(json.loads,open('prontoqa_train_inputs.jsonl')):
   s,q=(base64.b64decode(z[k],validate=True)for k in ('source','query'));B,_=blocks(G,s);V={bank.apply(srcnew,(b,))for b in B};V.discard(b'');ctx=len(contexts);contexts.append(q);nbytes+=len(q)
   for i in range(len(source.ops),len(old.ops)):
    w=bank.apply(i,(q,));ix=len(values);values.append(w);nbytes+=len(w);seen=set()
    for v in V:
     p=w.find(v)
     while p>=0:
      seen.add((p,p+len(v)));p=w.find(v,p+1)
    for a,b in sorted(seen):groups.append((ctx,i,ix,a,b))
    W.charge(sum(len(w)+len(v)for v in V),records=nbytes+4*len(groups),kind='actual complete cross-operator compatible occurrences')
   frames+=1
 except (Refused,MemoryError,RecursionError)as e:reason=str(e)
 out=dict(scope='actual source-only composed query extraction from actual source repeated sub-symbol matches, no answer/TEST',frames=frames,groups=len(groups),geometry_reason=reason)
 if frames!=1000:return out
 j=len(bank.ops);ref=len(op_ref(j));base=sum(len(raw_ref(a,b))for c,i,v,a,b in groups);K=defaultdict(int);offered=0;seenbytes=0;complete=True;reason=None
 try:
  for k,(c,i,v,a,b) in enumerate(groups):
   saving=len(raw_ref(a,b))-ref
   if saving<=0:continue
   w=values[v];o=Occurrence(k,i,w,a,b);P=tuple(position_offers(o,a,anchors,W,touching=False,runs=True));Q=tuple(position_offers(o,b,anchors,W,touching=False,runs=True))
   for p in set(P):
    for q in set(Q):
     op=Operation(1,Expr.slice(Expr.call(i,Expr.arg()),p,q))
     if op not in K:seenbytes+=len(op.wire())+4
     K[op]+=saving;offered+=1
   W.charge(len(P)*len(Q),records=nbytes+4*len(groups)+seenbytes,kind='actual all-use query composition offers')
 except (Refused,MemoryError,RecursionError)as e:complete=False;reason=str(e)
 best=None;tariff=len(cpwire(bank));priced=0
 for op,save in K.items():
    B=SpanBank(G,bank.ops+(op,),());w=cpwire(B);paid=save-(len(w)-tariff);priced+=1
    if paid>0 and(best is None or (paid,-len(w),op.wire())>(best[0],best[1],best[2])):best=(paid,-len(w),op.wire(),op,B)
 out.update(offer_complete=complete,offer_reason=reason,witnessed_operation_uses=offered,distinct_operations=len(K),priced_operations=priced,base_descriptor_bytes=base,base_bank_bytes=tariff,winner=bool(best))
 if best:
    _,_,_,op,B=best;cp=cpwire(B);N=read(cp,G);new=used=checked=0
    for c,i,v,a,b in groups:
       z=values[v][a:b];w=N.apply(j,(contexts[c],));oldn=len(raw_ref(a,b))
       if w==z and ref<oldn:new+=ref;used+=1
       else:new+=oldn
       checked+=1
    gain=base+tariff-new-len(cp);assert gain>=best[0]and gain>0
    Path('phase225_composed_query_bank.private.bin').write_bytes(cp);out.update(new_operations=1,total_operations=len(N.ops),new_bank_bytes=len(cp),used_descriptors=used,verified_descriptors=checked,paid_saving_bytes=gain,new_descriptor_bytes=new)
 return out
if __name__=='__main__':
 t=time.perf_counter();r=run(float(sys.argv[1]),int(sys.argv[2]));r['seconds']=time.perf_counter()-t;r['peak_RSS_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;Path('phase225_composed_query_operation.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
