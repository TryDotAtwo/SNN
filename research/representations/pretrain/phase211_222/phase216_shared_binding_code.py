"""Source-only shared substring extraction program learning.
Learn actual portable operations by exact all-use code savings under
observed prior source contexts, not target answers or ontology.
"""
import json,base64,time,resource,sys
from pathlib import Path
from collections import defaultdict,Counter
from phase194_joint_local import read_jml
from causal_span_binding import encode,decode,literal,copy,STOP
from span_binding_acquire import copy_occurrences,position_offers,InverseIndex,operation_wire
from learned_span_operations import Operation,SpanBank
from causal_native_package import u,blob,Reader,finish
from predictive_state_operations import Work,Refused

def blocks(G,s):
    P=[];C=[];p=0
    for b,d in G.blocks(s,False):
        x=p+len(b)
        if d:x+=len(G.tok.words[G.source_delims[d-1]])
        C.append(s[p:x]);P.append((len(C)-1,p,x));p=x
    assert p==len(s);return tuple(C),tuple(P)

def code(bank):return b'CSB2'+blob(bank.wire())
def read_code(w,G):
    R=Reader(w);assert R.raw(4)==b'CSB2';B=SpanBank.read(R.blob(),G);finish(R,code(B));return B
def op_ref(i,j):return b'\3'+u(i)+u(j)
def decode_mixed(s,w,C,bank):
    R=Reader(w);A=[]
    while True:
        t=R.raw(1)
        if t==STOP:
            if R.i!=len(R.z):raise ValueError('actual stopped binding code')
            return b''.join(A)
        if t==b'\0':A.append(R.blob())
        elif t==b'\1':
            p=R.uint();n=R.uint()
            if not n or p+n>len(s):raise ValueError('actual source copy')
            A.append(s[p:p+n])
        elif t==b'\3':
            i=R.uint();j=R.uint()
            if i>=len(C)or j>=len(bank.ops):raise ValueError('actual operation reference')
            A.append(bank.apply(j,(C[i],)))
        else:raise ValueError('actual mixed binding operation')

def run(sec,rec):
 t=time.perf_counter();W=Work(sys.maxsize,rec,sec);_,_,M=read_jml(Path('phase192_structured_local_local.private.bin').read_bytes());G=M.G;anchors={a for T in G.templates for a in T.anchors if a}|{G.tok.words[i]for i in G.source_delims};F=[];O=[];G0={};base=0;reason=None
 try:
  for i,z in enumerate(map(json.loads,open('prontoqa_train_inputs.jsonl'))):
   s,q=(base64.b64decode(z[k],validate=True)for k in ('source','query'));w,S,_=encode(s,q);C,P=blocks(G,s);F.append((s,q,S,C));base+=len(w)
   for x in S:
    if x.kind:G0[i,x.start,x.end]=len(copy(x.source,x.end-x.start))
   O.extend(copy_occurrences(s,q,S,i,contexts=P,W=W));W.charge(1,records=10*len(O)+3*len(G0),kind='actual source binding witness bank')
 except (Refused,MemoryError,RecursionError)as e:reason=str(e)
 out=dict(scope='actual source-only learned shared span extraction code, fixed observed canonical copy segmentation, no answer/TEST; not JML likelihood',frames=len(F),groups=len(G0),compatible_occurrences=len(O),base_wire_bytes=base,reason=reason)
 if len(F)!=1000 or reason:return out
 try:
  V=InverseIndex(O,lambda o,k:position_offers(o,k,anchors,W,touching=False,runs=True),lambda p,w:p.resolve(w),W,rec);offers=[];pareto={};seen=set();cells=V.rec
  for x in V.offers(operation_wire):
   if x.wire in seen:continue
   seen.add(x.wire);R=Reader(x.wire);op=Operation.read(R);finish(R,op.wire());D={}
   for i in x.occurrences:
    o=O[i];old=D.get(o.group)
    if old is None or (len(u(o.route)),o.route)<(len(u(old)),old):D[o.group]=o.route
   cells+=len(x.wire)+4+4*len(D)
   if cells>rec:raise Refused('actual retained shared extraction offer records')
   W.charge(len(D),cells,'actual operation occurrence postings');offers.append((op,D,x.wire));n=len(x.wire);pareto[n]=max(pareto.get(n,0),len(D))
  # Initial actual selected query wire for each group. Every operation
  # proposal is globally applied to ALL compatible group occurrences.
  cur=dict(G0);chosen=[];bank=SpanBank(G);choices={};gain=0;iterations=0;tests=0;used=set()
  while True:
   b=len(code(bank))if chosen else 4
   best=None
   for i,(op,D,w)in enumerate(offers):
    if i in used:continue
    j=len(chosen);delta=0
    for g,k in D.items():delta+=max(0,cur[g]-len(op_ref(k,j)))
    if not delta:continue
    P=SpanBank(G,tuple(chosen)+(op,),());cost=len(code(P))-b;paid=delta-cost;tests+=1
    if paid>0 and(best is None or (paid,-len(code(P)),w)>(best[0],best[1],best[2])):best=(paid,-len(code(P)),w,i,op,D,P,delta)
   W.charge(len(offers)+tests,cells,'actual exact all-use operation marginal offers')
   if best is None:break
   paid,_,_,i,op,D,P,delta=best;j=len(chosen);chosen.append(op);used.add(i);bank=P;gain+=paid;iterations+=1
   for g,k in D.items():
    n=len(op_ref(k,j))
    if n<cur[g]:cur[g]=n;choices[g]=(k,j)
  cp=code(bank)if chosen else b'CSB1';new=0;copies=0;verified=0
  if chosen:
   B=read_code(cp,G)
   for i,(s,q,S,C)in enumerate(F):
    z=bytearray()
    for x in S:
     g=(i,x.start,x.end)
     if not x.kind:z+=literal(q[x.start:x.end])
     elif g in choices:
      k,j=choices[g];assert B.apply(j,(C[k],))==q[x.start:x.end];z+=op_ref(k,j);copies+=1
     else:z+=copy(x.source,x.end-x.start)
    z+=STOP;assert decode_mixed(s,bytes(z),C,B)==q;new+=len(z);verified+=1
   assert base+4-(new+len(cp))==gain
   Path('phase216_shared_binding_bank.private.bin').write_bytes(cp)
  else:new=base;verified=len(F)
  out.update(offer_complete=True,offers=len(offers),inverse_records=V.rec,physical_bank_bytes=len(cp),chosen_operations=len(chosen),actual_operation_references=copies,baseline_paid_bytes=base+4,new_paid_bytes=new+len(cp),paid_saving_bytes=gain,canonical_decode_frames=verified,iterations=iterations,exact_marginal_tests=tests,source_offer_pareto=[(n,c)for n,c in sorted(pareto.items())if c>max((v for m,v in pareto.items()if m<n),default=-1)])
 except (Refused,MemoryError,RecursionError)as e:out.update(offer_complete=False,offer_reason=str(e))
 return out
if __name__=='__main__':
 t=time.perf_counter();r=run(float(sys.argv[1]),int(sys.argv[2]));r['seconds']=time.perf_counter()-t;r['peak_RSS_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;Path('phase216_shared_binding_code.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
