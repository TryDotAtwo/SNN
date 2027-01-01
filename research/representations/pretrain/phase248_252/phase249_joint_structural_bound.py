"""Actual source-only latent key operation learning from query demand.
Select simplest maximal-bound family by actual source geometry, not a
target answer. Learn compositional shared transformations; exact full
source partition, physical code, matched current direct input and replay.
Finite prototype, not global all-map or all-family claim.
"""
import sys,time,json,base64,hashlib,resource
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
 t=time.perf_counter();inp=Path('prontoqa_train_inputs.jsonl');I,Y=read_frames(str(inp),'prontoqa_train_answers.jsonl');X=tuple((r['source'],r['query'])for r in I);base,bank,G,D,w,pp,g,src=load();A=json.loads(Path('phase245_latent_key_stream.json').read_text());assert A['complete'];f=min(A['families'],key=lambda r:(len(set(r['features'])),-r['all_classes_raw_upper'],r['recipe'],r['features']));ids=tuple(f['features']);R=D[f['recipe']];F0=tuple(Feature(i,Ref.call(i,Ref.completed(0,1)))for i in ids);P=Problem(G,bank,R,F0);Q=tuple(field_masses(X,pp,F(*g),Path('phase170_ppm_byte.private.bin').read_bytes(),Path('phase192_structured_local_ratio.private.bin').read_bytes(),trusted=True,select=(1,)));bits=24;S=1<<bits;W=Work(sys.maxsize,records,sec);L=Limits(sys.maxsize,records,sec);H=Panel(P,L,W,bits,hashlib.sha256(inp.read_bytes()).hexdigest(),hashlib.sha256(base).hexdigest());frames=0;reason=None;old,_,_,_,_=decode_base(base);_,(S0,key,n0,rows,B0)=read_local(old);A0=B0.answers;by=[]
 for (s,q),y,(_,j,bx) in zip(X,Y,Q):
  by.append(rows[int(features(S0,s,q,W).get(key,0)>n0)].prob(A0,y))
  with View(G,bank,((0,s),),1,L,cache_cells=records)as V:H.add(V,q,bx,current(V,D,w,q,bx),object())
  frames+=1
 H.seal(len(X));cap=H.all_class_upper(fallback='current')//(8*S);anchors=tuple({a for T in G.templates for a in T.anchors if a}|{G.tok.words[i]for i in G.source_delims});C=Catalog((H,),W,L,records,cap,anchors)
 try:C.observe(all_ops=False,substrings=True,trie=True,reuse=True)
 except (Refused,WorkRefused,MemoryError,RecursionError)as e:reason=str(e)
 T=C.offers();print('transform offers',len(T),reason,flush=True);out=dict(scope='actual TRAIN same structural key maps as phase247; perfect RAW ANSWER optimistic all-rate joint bound; same source direct base, no actual class head/TEST',recipe=f['recipe'],features=list(ids),frames=frames,raw_all_class_upper=f['all_classes_raw_upper'],transform_offers=len(T),acquisition_complete=reason is None,acquisition_reason=reason,acquire_stats=dict(C.stats))
 E=Evaluator((H,),L,W,cache_cells=max(0,records-L.live));cells=tuple(sorted(H.post));B={};count=0;reason=None
 try:
  for A0 in T:
   labels,K,R0=E.materialize(A0);x=R0[0];k=sig(labels,cells);cp=wire(base,G,bank,K,x,F(1,2));oldB=B.get(k)
   if oldB is None or len(cp)<oldB[0]:B[k]=(len(cp),labels,K,x)
   count+=1
   if count%1000==0:print('partitions',count,len(B),flush=True)
 except (Refused,WorkRefused,MemoryError,RecursionError)as e:reason=str(e)
 out.update(priced_transform_offers=count,source_partitions=len(B),partition_complete=reason is None,partition_reason=reason);E.close();print('source partitions',len(B),flush=True);state=State(H,F(1,2),fallback='current');done=0;screened=0;retained=[];maxupper=None;reason=None
 try:
  for k,(n,labels,K,x) in sorted(B.items(),key=lambda a:a[1][0]):
   Z=state.trial(labels);R0=state.ratios(Z);changed={i:(a,b)for i,_,a,b,_ in Z.changed};R1=[]
   for i,((l,h),b)in enumerate(zip(R0,by)):
    n0,hits=changed.get(i,state.nh[i]);u=F(1)if not n0 else h/b;R1.append((u,u))
   fee0=8*(n-len(base))*S;U=sum(ticks(max(F(1),h),bits)[1]for l,h in R1)-fee0
   if U>0:
    Q0=fit_rate(R1,bits);U=min(z[3]for z in Q0)-fee0
    if U>0:
     rate=max(Q0,key=lambda a:a[1])[0];retained.append((U,wire(base,G,bank,K,x,rate)))
   screened+=U<=0;maxupper=U if maxupper is None else max(maxupper,U);done+=1
 except (Refused,WorkRefused,MemoryError,RecursionError)as e:reason=str(e)
 if retained:
  C0=sorted(retained,key=lambda a:-a[0]);q=b'JKB1'+blob(hashlib.sha256(base).digest())+put(len(C0))
  for v,cp in C0:q+=put(v)+blob(cp)
  Path('phase249_joint_structural_candidates.private.bin').write_bytes(q)
 out.update(fitted_partitions=done,perfect_answer_excluded=screened,retained=len(retained),fit_complete=done==len(B)and reason is None,fit_reason=reason,max_perfect_answer_paid_upper_bits=None if maxupper is None else maxupper/S)
 state.close();H.close();out.update(seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);return out
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase249_joint_structural_bound.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
