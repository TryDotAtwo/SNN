"""Source-only one-step exact all-use learning of a composed extractor.
Actual shared repeated subspan descriptors from prior source op outputs.
No answer labels, no claim of raw JML or semantic gain.
"""
import json,base64,time,resource,sys
from pathlib import Path
from collections import defaultdict
from phase194_joint_local import read_jml
from phase216_shared_binding_code import read_code,blocks
from phase219_query_binding_bank import read as read_query,cpwire,raw_ref,op_ref
from multi_span_binding import Memory
from span_binding_acquire import Occurrence,position_offers
from learned_span_operations import Operation,Expr,SpanBank
from predictive_state_operations import Work,Refused

def run(sec,rec):
 t=time.perf_counter();W=Work(sys.maxsize,rec,sec);_,_,M=read_jml(Path('phase192_structured_local_local.private.bin').read_bytes());G=M.G;source=read_code(Path('phase217_shared_binding_bank.private.bin').read_bytes(),G);bank=read_query(Path('phase219_query_binding_bank.private.bin').read_bytes(),G);assert tuple(bank.ops[:len(source.ops)])==source.ops;anchors={a for T in G.templates for a in T.anchors if a}|{G.tok.words[i]for i in G.source_delims};contexts=[];values=[];groups=[];frames=0;reason=None;nbytes=0
 try:
  for z in map(json.loads,open('prontoqa_train_inputs.jsonl')):
   s=base64.b64decode(z['source'],validate=True);B,_=blocks(G,s);m=Memory()
   for b in B:
    ctx=len(contexts);contexts.append(b);nbytes+=len(b);A=tuple(source.apply(i,(b,))for i in range(len(source.ops)))
    for i,w in enumerate(A):
     ix=len(values);values.append(w);nbytes+=len(w);zz,X,v=m.encode(w);assert m.decode(zz)==w
     for x in X:
      if x.kind:groups.append((ctx,i,ix,x.start,x.end))
     W.charge(v,records=nbytes+4*len(groups)+len(values),kind='actual source repeated composite descriptors')
    for w in A:m.append(w)
   frames+=1
 except (Refused,MemoryError,RecursionError)as e:reason=str(e)
 out=dict(scope='actual source-only composed operator descriptor code; no answer/TEST',frames=frames,expected_frames=1000,groups=len(groups),geometry_reason=reason)
 if frames!=1000:return out
 j=len(bank.ops);ref=len(op_ref(j));base=sum(len(raw_ref(a,b))for c,i,v,a,b in groups);K=defaultdict(int);offered=0;seenbytes=0;complete=True;reason=None
 try:
  for k,(c,i,v,a,b) in enumerate(groups):
   saving=len(raw_ref(a,b))-ref
   if saving<=0:continue
   w=values[v];o=Occurrence(k,i,w,a,b);P=tuple(position_offers(o,a,anchors,W,touching=False,runs=True));Q=tuple(position_offers(o,b,anchors,W,touching=False,runs=True))
   # Both endpoints are witnessed in same actual output.
   for p in set(P):
    for q in set(Q):
     op=Operation(1,Expr.slice(Expr.call(i,Expr.arg()),p,q))
     if op not in K:seenbytes+=len(op.wire())+4
     K[op]+=saving;offered+=1
   W.charge(len(P)*len(Q),records=nbytes+4*len(groups)+len(values)+seenbytes,kind='actual all-use composed op')
 except (Refused,MemoryError,RecursionError)as e:complete=False;reason=str(e)
 best=None;tariff=len(cpwire(bank));priced=0
 for op,save in K.items():
    B=SpanBank(G,bank.ops+(op,),());w=cpwire(B);paid=save-(len(w)-tariff);priced+=1
    if paid>0 and(best is None or (paid,-len(w),op.wire())>(best[0],best[1],best[2])):best=(paid,-len(w),op.wire(),op,B)
 out.update(offer_complete=complete,offer_reason=reason,witnessed_operation_uses=offered,distinct_operations=len(K),priced_operations=priced,base_descriptor_bytes=base,base_bank_bytes=tariff,winner=bool(best))
 if best:
    _,_,_,op,B=best;cp=cpwire(B);from phase219_query_binding_bank import read;N=read(cp,G);new=used=checked=0
    # Full decoded value descriptor match, including any additional
    # occurrences where same output value can be reconstructed exactly.
    for c,i,v,a,b in groups:
       z=values[v][a:b];w=N.apply(j,(contexts[c],));old=len(raw_ref(a,b))
       if w==z and ref<old:new+=ref;used+=1
       else:new+=old
       checked+=1
    gain=base+tariff-new-len(cp);assert gain>=best[0]and gain>0
    Path('phase224_composed_bank.private.bin').write_bytes(cp);out.update(new_operations=1,total_operations=len(N.ops),new_bank_bytes=len(cp),used_descriptors=used,verified_descriptors=checked,paid_saving_bytes=gain,new_descriptor_bytes=new)
 return out
if __name__=='__main__':
 t=time.perf_counter();r=run(float(sys.argv[1]),int(sys.argv[2]));r['seconds']=time.perf_counter()-t;r['peak_RSS_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;Path('phase224_composed_operation.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
