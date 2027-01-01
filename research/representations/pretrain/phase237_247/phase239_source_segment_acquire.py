"""Actual self-supervised causal source segment recipe acquisition.
Only previously completed delimiter events become source rows. Target
segment is never in provider. Actual copied role outputs propose syntax.
No query/answer targets, no TEST, no raw likelihood claim yet.
"""
import sys,time,json,base64,hashlib,resource
from pathlib import Path
from collections import defaultdict
from contextlib import contextmanager
from phase194_joint_local import read_jml
from phase216_shared_binding_code import read_code,op_ref
from phase219_query_binding_bank import read as read_bank
from phase238_source_segment_geometry import segment
from jml_symbol_mass import first_delimiter_segments
from dynamic_clause_memory import Ref
from causal_join_emitter import Catalog
from joint_latent_parse import Limits,Refused
from predictive_state_operations import Work,Refused as WorkRefused
from phase165_joint_raw_grammar import blob
from raw_lexical_odds import put

class Prior:
 """Actual completed source rows for this declared call/completed
 Ref menu. Direct byte operation on exactly completed raw segment.
 No source prefix reparse and no tokenizer trailing empty context.
 """
 def __init__(self,G,bank,src,L):self.G=G;self.bank=bank;self.src=src;self.L=L;self.target_field=1;self.rows=defaultdict(list);self.values={};self.n=0
 def append(self,w):
  G=self.G;items=tuple(G.blocks(w,False));assert len(items)>=1;raw,d=items[0];assert d and raw+G.tok.words[G.source_delims[d-1]]==w and all(not b and not k for b,k in items[1:]);t,_=G.parse(raw);D={j:self.bank.apply(j,(w,))for j in self.src};self.rows[(0,t)].append((self.n,D))
  for j,x in D.items():
   if not x:continue
   z=op_ref(self.n,j);old=self.values.get(x)
   if old is None or len(z)<len(old[2]):self.values[x]=(self.n,j,z)
  self.n+=1
 def occurrence_rows(self,route,R):
  if any(r.kind!=3 or r.args!=(Ref.completed(0,1),)or r.argument not in self.src for r in R):raise ValueError('actual complete source call menu only')
  for i,D in self.rows.get(route,()):self.L.charge(1+len(R));yield i,tuple(D[r.argument]for r in R)
 @contextmanager
 def projected(self,route,R):yield frozenset(x for _,x in self.occurrence_rows(route,R))

def run(sec,records):
 t=time.perf_counter();inp=Path('prontoqa_train_inputs.jsonl');X=tuple(base64.b64decode(r['source'],validate=True)for r in map(json.loads,inp.open()));_,_,M=read_jml(Path('phase192_structured_local_local.private.bin').read_bytes());G=M.G;s0=read_code(Path('phase217_shared_binding_bank.private.bin').read_bytes(),G);q0=read_bank(Path('phase219_query_binding_bank.private.bin').read_bytes(),G);s1=read_bank(Path('phase224_composed_bank.private.bin').read_bytes(),G);bank=read_bank(Path('phase225_composed_query_bank.private.bin').read_bytes(),G);src=tuple(range(len(s0.ops)))+tuple(range(len(q0.ops),len(s1.ops)));assert bank.ops[:len(s1.ops)]==s1.ops
 prior=json.loads(Path('phase238_source_segment_geometry.json').read_text());assert prior['complete'];cap=int(prior['raw_source_nll_bits'][1]//8);D=tuple(G.tok.words[i]for i in G.source_delims);W=Work(sys.maxsize,records,sec);L=Limits(sys.maxsize,records,sec);ports={(0,k):tuple(Ref.call(j,Ref.completed(0,1))for j in src)for k in range(len(G.templates))};C=Catalog(G,bank,ports,W,records,cap);frames=events=offers=0;reason=None
 try:
  for s in X:
   V=Prior(G,bank,src,L)
   for a,b,st in first_delimiter_segments(s,D):
    if st:continue
    w=s[a:b];_,P=segment(w,V.values,W);spans=tuple((l,r)for l,r,i,j in P)
    if spans:C.observe(V,w,spans,all_equalities=False,bridges=False);offers+=1
    V.append(w);events+=1
   frames+=1
   if frames%100==0:print('source recipes',frames,events,len(C.defs),round(time.perf_counter()-t,2),flush=True)
 except (Refused,WorkRefused,MemoryError,RecursionError)as e:reason=str(e)
 T=C.offers();direct=sum(x in set(x.independent())for x in T);z=b'CSQ1'+blob(bank.wire())+blob(hashlib.sha256(inp.read_bytes()).digest())+put(len(T))
 for x in T:z+=blob(x.wire(G))+put(C.defs[x])
 Path('phase239_source_segment_recipes.private.bin').write_bytes(z)
 return dict(scope='actual source-only self-supervised prior-completed delimiter event recipe acquisition, no query/answer targets or TEST; finite source-compatible menu',frames=frames,expected_frames=len(X),delimiter_events=events,acquisition_events=offers,recipes=len(T),independent_recipes=direct,stats=dict(C.stats),complete=frames==len(X) and reason is None,reason=reason,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase239_source_segment_acquire.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
