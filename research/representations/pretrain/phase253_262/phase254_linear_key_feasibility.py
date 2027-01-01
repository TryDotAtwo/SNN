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
from latent_raw_features import _bits
from linear_key_operation import KeyOp
from phase234_query_library import wire as wire_query

def run(sec,records):
 t=time.perf_counter();inp='prontoqa_train_inputs.jsonl';ans='prontoqa_train_answers.jsonl';I,Y=read_frames(inp,ans);X=tuple((r['source'],r['query'])for r in I);base,bank,G,D,w,pp,g,src=load();old,_,_,_,_=__import__('phase234_query_library').decode(base);_,(S,key,n,rows,B)=read_local(old);A=B.answers;assert len(A)>=2
 F0=json.loads(Path('phase245_latent_key_stream.json').read_text());assert F0['complete'];f=min(F0['families'],key=lambda r:(len(set(r['features'])),-r['all_classes_raw_upper'],r['recipe'],r['features']));ids=tuple(f['features']);R=D[f['recipe']];P=Problem(G,bank,R,tuple(Feature(i,Ref.call(i,Ref.completed(0,1)))for i in ids));Q=tuple(field_masses(X,pp,F(*g),Path('phase170_ppm_byte.private.bin').read_bytes(),Path('phase192_structured_local_ratio.private.bin').read_bytes(),trusted=True,select=(1,)));bits=24;scale=1<<bits;W=Work(sys.maxsize,records,sec);L=Limits(sys.maxsize,records,sec);H=Panel(P,L,W,bits,hashlib.sha256(Path(inp).read_bytes()+Path(ans).read_bytes()).hexdigest(),hashlib.sha256(base).hexdigest());by=[];terms=[];NLL=0
 for (s,q),y,(_,j,bx)in zip(X,Y,Q):
  r=rows[int(features(S,s,q,W).get(key,0)>n)];by.append(r.prob(A,y));a=F(int(y==A[0]))-r.prob(A,A[0]);terms.append((a,a));NLL+=ticks(1/by[-1],bits)[1]
  with View(G,bank,((0,s),),1,L,cache_cells=records)as V:H.add(V,q,bx,current(V,D,w,q,bx),object())
 H.seal(len(X));alpha=F(*f['rate']);state=State(H,alpha,fallback='original');cells=tuple(sorted(H.post));assert len(set(g for g,w0 in cells))==1;M=max(map(lambda c:len(c[1]),cells));V=tuple((1,)+_bits(c[1],M)for c in cells);dim=len(V[0]);basis={}
 # Actual fixed feature row span over GF(2), integer bitset Gaussian
 # elimination. This is amortized across ALL actual candidate maps.
 for j in range(dim):
  r=sum(v[j]<<i for i,v in enumerate(V));z=1<<j
  while r:
   k=r.bit_length()-1
   if k not in basis:basis[k]=(r,z);break
   a,b=basis[k];r^=a;z^=b
 def solve(labels):
  r=sum(int(bool(labels.get(c,0)))<<i for i,c in enumerate(cells));z=0
  while r:
   k=r.bit_length()-1
   if k not in basis:return None
   a,b=basis[k];r^=a;z^=b
  return tuple((z>>j)&1 for j in range(dim))
 J=contrast(H,{},alpha,answer_terms=terms);seed={c for c,(l,h)in J['answer_gradient'].items()if l>0};maps=directions(H,alpha,seed,answer_terms=terms)
 def offers():yield from maps;yield from state.births()
 seen=set();proposed=feasible=0;C=[];reason=None;best=None
 try:
  for labels in offers():
   k=sig(labels,cells)
   if k in seen:continue
   seen.add(k);proposed+=1;z=solve(labels)
   if z is None:continue
   feasible+=1;O=[]
   for row in (z,(z[0]^1,)+z[1:]):
    K0=KeyOp.from_rows(2,(M,),(row,),b'\0');O.append(K0)
   K0=min(O,key=lambda a:len(a.wire()));Z0={};J0={}
   for c in cells:
    p=labels.get(c,0);v=K0.apply((c[1],));assert p not in Z0 or Z0[p]==v;assert v not in J0 or J0[v]==p;Z0[p]=v;J0[v]=p
   T=state.trial(labels);R0=state.ratios(T);changed={i:(n,h)for i,_,n,h,_ in T.changed};R1=[]
   for i,((l,h),b)in enumerate(zip(R0,by)):
    n,hits=changed.get(i,state.nh[i]);u=h if not n else h/b;R1.append((u,u))
   # Safe optimistic physical lower only: actual merged direct recipe
   # absent key columns + actual standalone operation CODE bytes. Do
   # not call this a deployed SpanBank codec or a verified paid win.
   minimum=8*(len(wire_query(old,bank,G,D+(P.direct(),),w+(1,)))-len(base))*scale;fee=minimum;u=sum(ticks(max(F(1),v),bits)[1]for l,v in R1)-fee
   if u>0:u=min(a[3]for a in fit_rate(R1,bits))-fee
   C.append(dict(linear_code_bytes=len(K0.wire()),source_partition_classes=len(Z0),optimistic_joint_paid_upper_bits=u/scale,standalone_component_paid_upper_bits=u/scale-8*len(K0.wire())))
   if best is None or u>best[0]:best=(u,K0,labels)
 except (Refused,WorkRefused,MemoryError,RecursionError)as e:reason=str(e)
 out=dict(scope='actual TRAIN affine GF(2) bounded raw-byte feature map synthesis for same raw-answer contrast/demand binary partitions; exact source feasibility, standalone physical LinearKey component only, no deployed model/TEST',frames=len(X),raw_key_cells=len(cells),max_observed_raw_feature_bytes=M,feature_dimension=dim,feature_row_rank=len(basis),proposed=proposed,feasible=feasible,complete=reason is None,reason=reason,results=C,max_optimistic_joint_paid_upper_bits=None if best is None else best[0]/scale,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 if best is not None and best[0]>0:Path('phase254_linear_key_candidate.private.bin').write_bytes(best[1].wire())
 state.close();H.close();return out
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase254_linear_key_feasibility.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
