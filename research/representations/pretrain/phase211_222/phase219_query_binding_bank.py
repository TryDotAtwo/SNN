"""Learn query-side shared extraction operators from input-only
selected source-copy span values. Actual two-part descriptor code;
no answer labels or prediction claim. Earlier source op bank shared.
"""
import json,base64,time,resource,sys
from pathlib import Path
from phase194_joint_local import read_jml
from phase216_shared_binding_code import read_code,code
from causal_span_binding import encode
from span_binding_acquire import Occurrence,position_offers,InverseIndex,operation_wire
from learned_span_operations import Operation,SpanBank
from causal_native_package import u,blob,Reader,finish
from predictive_state_operations import Work,Refused

def raw_ref(a,b):return b'\0'+u(a)+u(b-a)
def op_ref(i):return b'\1'+u(i)
def cpwire(bank):return b'QSB1'+blob(bank.wire())
def read(w,G):
    R=Reader(w);assert R.raw(4)==b'QSB1';B=SpanBank.read(R.blob(),G);finish(R,cpwire(B));return B
def descriptor_decode(q,w,B):
    R=Reader(w);A=[]
    for i in range(R.uint()):
        t=R.raw(1)
        if t==b'\0':
            a=R.uint();n=R.uint()
            if a+n>len(q)or not n:raise ValueError('actual query span reference')
            A.append(q[a:a+n])
        elif t==b'\1':A.append(B.apply(R.uint(),(q,)))
        else:raise ValueError('actual query operator reference')
    if R.i!=len(R.z):raise ValueError('actual complete descriptor')
    return tuple(A)

def run(sec,rec):
 t=time.perf_counter();W=Work(sys.maxsize,rec,sec);_,_,M=read_jml(Path('phase192_structured_local_local.private.bin').read_bytes());G=M.G;seen0=read_code(Path('phase217_shared_binding_bank.private.bin').read_bytes(),G);basecp=cpwire(seen0);anchors={a for T in G.templates for a in T.anchors if a}|{G.tok.words[i]for i in G.query_delims};O=[];F=[];G0={};base=0
 for i,z in enumerate(map(json.loads,open('prontoqa_train_inputs.jsonl'))):
    s,q=(base64.b64decode(z[k],validate=True)for k in ('source','query'));_,S,_=encode(s,q);S=tuple(x for x in S if x.kind);F.append((q,S));base+=len(u(len(S)))
    for x in S:
        k=(i,x.start,x.end);O.append(Occurrence(k,0,q,x.start,x.end));G0[k]=len(raw_ref(x.start,x.end));base+=G0[k]
 out=dict(scope='actual source-only shared query span descriptor operation code, no answer/TEST/JML claim',frames=len(F),groups=len(O),base_descriptor_bytes=base,source_initial_ops=len(seen0.ops))
 V=InverseIndex(O,lambda o,k:position_offers(o,k,anchors,W,touching=False,runs=True),lambda p,w:p.resolve(w),W,rec);cur=dict(G0);chosen=list(seen0.ops);bank=seen0;choices={};used={x.wire()for x in chosen};gain=0;iterations=0;tests=0;offers_count=0;complete=True;reason=None
 # Price every actual complete shared operation, update all uses.
 while True:
  b=len(cpwire(bank));best=None;scanned=0;seen=set();seenbytes=0;j=len(chosen)
  try:
   for x in V.offers(operation_wire):
    if x.wire in seen:continue
    seen.add(x.wire);seenbytes+=len(x.wire);scanned+=1
    if x.wire in used:continue
    D=tuple(g for g in x.groups if len(op_ref(j))<cur[g])
    if not D:continue
    R=Reader(x.wire);op=Operation.read(R);finish(R,op.wire());delta=sum(cur[g]-len(op_ref(j))for g in D);P=SpanBank(G,tuple(chosen)+(op,),());cost=len(cpwire(P))-b;paid=delta-cost;tests+=1
    if paid>0 and(best is None or (paid,-len(cpwire(P)),x.wire)>(best[0],best[1],best[2])):best=(paid,-len(cpwire(P)),x.wire,op,D,P)
    W.charge(1,records=V.rec+seenbytes+3*len(cur)+len(D),kind='actual streaming query op marginal')
  except (Refused,MemoryError,RecursionError)as e:complete=False;reason=str(e)
  offers_count=max(offers_count,scanned)
  if best is None:break
  paid,_,w,op,D,P=best;j=len(chosen);chosen.append(op);used.add(w);bank=P;gain+=paid;iterations+=1
  for g in D:
   cur[g]=len(op_ref(j));choices[g]=j
  if not complete:break
 cp=cpwire(bank);B=read(cp,G);new=0;verified=0;refs=0
 for i,(q,S)in enumerate(F):
  z=bytearray(u(len(S)));values=[]
  for x in S:
   g=(i,x.start,x.end);values.append(q[x.start:x.end])
   if g in choices:
    j=choices[g];assert B.apply(j,(q,))==values[-1];z+=op_ref(j);refs+=1
   else:z+=raw_ref(x.start,x.end)
  assert descriptor_decode(q,bytes(z),B)==tuple(values);new+=len(z);verified+=1
 assert base+len(basecp)-(new+len(cp))==gain
 if iterations:Path('phase219_query_binding_bank.private.bin').write_bytes(cp)
 out.update(offer_complete=complete,reason=reason,offers=offers_count,exact_marginal_tests=tests,new_operations=iterations,total_operations=len(B.ops),full_bank_bytes=len(cp),base_bank_bytes=len(basecp),operation_references=refs,baseline_paid_bytes=base+len(basecp),new_paid_bytes=new+len(cp),paid_saving_bytes=gain,verified_frames=verified,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);return out
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase219_query_binding_bank.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
