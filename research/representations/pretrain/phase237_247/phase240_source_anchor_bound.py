"""Actual complete source-only anchor-support raw upper for the finite
causal source segment recipe bank. Invalid dynamic outputs fall back to
old; valid observed delimiter hit requires ordered render anchors.
No answer/TEST, no claim of actual paid source gain.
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
from phase165_joint_raw_grammar import blob
from raw_lexical_odds import put

def compatible(w,A):
 if len(A)==1:return w==A[0]
 if not w.startswith(A[0])or not w.endswith(A[-1])or len(A[0])+len(A[-1])>len(w):return False
 p=len(A[0]);e=len(w)-len(A[-1])
 for a in A[1:-1]:
  q=w.find(a,p,e)
  if q<0:return False
  p=q+len(a)
 return p<=e

class Index:
 def __init__(self,groups):
  self.tree={};self.always=[];self.groups=groups
  for i,A in enumerate(groups):
   x=max(A,key=len)
   if not x:self.always.append(i);continue
   D=self.tree
   for c in x:D=D.setdefault(c,{})
   D.setdefault(-1,[]).append(i)
 def candidates(self,w):
  S=set(self.always)
  for i in range(len(w)):
   D=self.tree
   for c in w[i:]:
    if c not in D:break
    D=D[c];S.update(D.get(-1,()))
  return tuple(i for i in S if compatible(w,self.groups[i]))

def run(sec,records):
 t=time.perf_counter();inp=Path('prontoqa_train_inputs.jsonl');X=tuple((base64.b64decode(r['source'],validate=True),base64.b64decode(r['query'],validate=True))for r in map(json.loads,inp.open()));base=Path('phase234_causal_query_library.private.bin').read_bytes();old,bank,G,D,w=decode(base);pp,g,M=read_jml(Path('phase192_structured_local_local.private.bin').read_bytes());assert G.wire()==M.G.wire();R=Reader(Path('phase239_source_segment_recipes.private.bin').read_bytes());assert R.raw(4)==b'CSQ1' and SpanBank.read(R.blob(),G).wire()==bank.wire() and R.blob()==hashlib.sha256(inp.read_bytes()).digest();T=[]
 for _ in range(R.uint()):
  z=R.blob();r=Reader(z);x=Recipe.read(r,G);finish(r,x.wire(G));support=R.uint();assert x.render.op is None;T.append((x,support))
 assert R.i==len(R.z);groups=tuple(dict.fromkeys(x.render.anchors for x,s in T));I={g:i for i,g in enumerate(groups)};ix=Index(groups);U=[0]*len(groups);H=[0]*len(groups);delims=tuple(G.tok.words[i]for i in G.source_delims);bits=24;S=1<<bits;W=Work(sys.maxsize,records,sec);frames=events=matches=0;reason=None
 try:
  for i,j,A in symbol_masses(X,pp,F(*g),Path('phase170_ppm_byte.private.bin').read_bytes(),Path('phase192_structured_local_ratio.private.bin').read_bytes(),trusted=True,select=(0,)):
   s=X[i][0]
   for a,b,st in first_delimiter_segments(s,delims):
    if st:continue
    x=s[a:b];lo=F(1)
    for m,n in A[a:b]:lo*=m
    h=ticks(1/lo,bits)[1];K=ix.candidates(x);W.charge(1+len(K),kind='actual causal segment anchor support')
    for k in K:U[k]+=h;H[k]+=1
    matches+=len(K);events+=1
   frames+=1
 except (Refused,MemoryError,RecursionError)as e:reason=str(e)
 # Actual fixed incremental JSG1 wrapper with existing bank and raw STOP
 # law, no new op duplication; positive rate shortest ULEB pair.
 out=[];S0=[]
 for i,(x,support)in enumerate(T):
  k=I[x.render.anchors];fee=8*(len(b'JSG1'+blob(base)+blob(x.wire(G))+put(1)+put(2))-len(base))*S;v=U[k]-fee;out.append(v)
  if v>0:S0.append((i,v))
 complete=frames==len(X)and reason is None
 if complete:
  z=b'SUB1'+blob(hashlib.sha256(Path('phase239_source_segment_recipes.private.bin').read_bytes()).digest())+put(len(S0))
  for i,v in sorted(S0,key=lambda a:(-a[1],a[0])):z+=put(i)+put(v)
  Path('phase240_source_anchor_survivors.private.bin').write_bytes(z)
 return dict(scope='actual complete source-only fixed JSG1 incremental recipe anchor-support bound, not complete generated witness/likelihood; no TEST',frames=frames,expected=len(X),delimiter_events=events,complete=complete,reason=reason,recipes=len(T),anchor_groups=len(groups),matched_group_events=matches,physical_anchor_exclusions=len(T)-len(S0)if complete else None,survivors=len(S0),max_paid_upper_bits=max(out)/S,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase240_source_anchor_bound.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
