"""Actual exact prior-witness source support upper for finite JSG1
recipes. Non-hit invalid outcomes optimistically fall back old: for
valid observed segment, expert/old <= 1+(h/n)(1/Blo-1). Thus all
continuous gate gains bounded before invalid-output inventory or fit.
"""
import sys,time,json,hashlib,resource,base64
from pathlib import Path
from fractions import Fraction as F
from collections import defaultdict
from causal_native_package import Reader,finish
from phase194_joint_local import read_jml
from phase234_query_library import decode
from learned_span_operations import SpanBank
from causal_join_emitter import Recipe
from jml_symbol_mass import symbol_masses,first_delimiter_segments
from predictive_state_operations import Work,Refused,ticks
from joint_latent_parse import Limits,Refused as ParseRefused
from phase239_source_segment_acquire import Prior
from phase240_source_anchor_bound import Index
from phase165_joint_raw_grammar import blob
from raw_lexical_odds import put

def run(sec,records):
 t=time.perf_counter();inp=Path('prontoqa_train_inputs.jsonl');X=tuple((base64.b64decode(r['source'],validate=True),base64.b64decode(r['query'],validate=True))for r in map(json.loads,inp.open()));base=Path('phase234_causal_query_library.private.bin').read_bytes();old,bank,G,D,w=decode(base);pp,g,M=read_jml(Path('phase192_structured_local_local.private.bin').read_bytes());assert G.wire()==M.G.wire();path=Path('phase239_source_segment_recipes.private.bin');R=Reader(path.read_bytes());assert R.raw(4)==b'CSQ1'and SpanBank.read(R.blob(),G).wire()==bank.wire()and R.blob()==hashlib.sha256(inp.read_bytes()).digest();T=[]
 for _ in range(R.uint()):
  z=R.blob();r=Reader(z);x=Recipe.read(r,G);finish(r,x.wire(G));R.uint();T.append(x)
 assert R.i==len(R.z);R=Reader(Path('phase240_source_anchor_survivors.private.bin').read_bytes());assert R.raw(4)==b'SUB1'and R.blob()==hashlib.sha256(path.read_bytes()).digest();J=[]
 for _ in range(R.uint()):J.append(R.uint());R.uint()
 assert R.i==len(R.z)and len(set(J))==len(J);groups=tuple(dict.fromkeys(T[i].render.anchors for i in J));ix=Index(groups);I=defaultdict(list)
 for k,i in enumerate(J):I[groups.index(T[i].render.anchors)].append(k)
 src=tuple(sorted({r.argument for i in J for a in T[i].atoms for r,v in a.columns}));U=[0]*len(J);H=[0]*len(J);Z=[0]*len(J);delims=tuple(G.tok.words[i]for i in G.source_delims);bits=24;S=1<<bits;W=Work(sys.maxsize,records,sec);L=Limits(sys.maxsize,records,sec);frames=events=calls=0;reason=None
 try:
  for i,j,A in symbol_masses(X,pp,F(*g),Path('phase170_ppm_byte.private.bin').read_bytes(),Path('phase192_structured_local_ratio.private.bin').read_bytes(),trusted=True,select=(0,)):
   s=X[i][0];V=Prior(G,bank,src,L)
   for a,b,st in first_delimiter_segments(s,delims):
    if st:continue
    w=s[a:b];lo=F(1)
    for m,n in A[a:b]:lo*=m
    for k in ix.candidates(w):
     for q in I[k]:
      n,h,_=T[J[q]].counts(V,w);calls+=1;Z[q]+=bool(n)
      if h:U[q]+=ticks(1+F(h,n)*(1/lo-1),bits)[1];H[q]+=1
    V.append(w);events+=1
   frames+=1
   if frames%100==0:print('support',frames,calls,round(time.perf_counter()-t,2),flush=True)
 except (Refused,ParseRefused,MemoryError,RecursionError)as e:reason=str(e)
 complete=frames==len(X)and reason is None;out=[];keep=[]
 for q,i in enumerate(J):
  x=T[i];fee=8*(len(b'JSG1'+blob(base)+blob(x.wire(G))+put(1)+put(2))-len(base))*S;v=U[q]-fee;out.append(v)
  if v>0:keep.append((i,v,H[q]))
 if complete:
  z=b'SUB2'+blob(hashlib.sha256(path.read_bytes()).digest())+put(len(keep))
  for i,v,h in sorted(keep,key=lambda a:(-a[1],a[0])):z+=put(i)+put(v)+put(h)
  Path('phase241_source_support_survivors.private.bin').write_bytes(z)
 return dict(scope='actual complete source-only fixed JSG1 single recipe exact target-support raw upper, invalid branches optimistically old; no full likelihood fit, no TEST',frames=frames,expected=len(X),delimiter_events=events,complete=complete,reason=reason,anchor_survivors=len(J),exact_count_calls=calls,excluded=len(J)-len(keep)if complete else None,survivors=len(keep),max_paid_upper_bits=max(out)/S if complete else None,top_actual_hit_count=max(H),seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase241_source_support_bound.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
