"""Actual prior-source causal query generator proposal acquisition.
No answer labels; heldout sealed. Candidate handles are actual typed
anonymous source joins and complete raw query renderers, not per-frame
lookup or label. Complete scope: source witness menu without latent bridge
expansion, not every possible program.
"""
import sys,time,json,hashlib,resource,base64
from pathlib import Path
from raw_lexical_odds import put
from phase194_joint_local import read_local,read_jml
from phase216_shared_binding_code import read_code
from phase219_query_binding_bank import read as read_bank
from phase165_joint_raw_grammar import blob
from causal_span_binding import encode as span_encode
from dynamic_clause_memory import Ref
from causal_join_emitter import View
from causal_join_bridge import BridgeCatalog as Catalog
from joint_latent_parse import Limits,Refused
from predictive_state_operations import Work,Refused as WorkRefused
from jml_field_mass import field_masses
from fractions import Fraction as F
from predictive_state_operations import ticks

def run(sec,records):
 t=time.perf_counter();inp=Path('prontoqa_train_inputs.jsonl');X=tuple((base64.b64decode(r['source'],validate=True),base64.b64decode(r['query'],validate=True))for r in map(json.loads,inp.open()));old=Path('phase194_local_joint_direct.private.bin').read_bytes();jml,_=read_local(old);pp,g,M=read_jml(jml);G=M.G
 sourcebank=read_code(Path('phase217_shared_binding_bank.private.bin').read_bytes(),G);qbank=read_bank(Path('phase219_query_binding_bank.private.bin').read_bytes(),G);sbank=read_bank(Path('phase224_composed_bank.private.bin').read_bytes(),G);bank=read_bank(Path('phase225_composed_query_bank.private.bin').read_bytes(),G);ns=len(sourcebank.ops);nq=len(qbank.ops);ns2=len(sbank.ops);assert tuple(bank.ops[:ns])==sourcebank.ops and tuple(bank.ops[:nq])==qbank.ops and tuple(bank.ops[:ns2])==sbank.ops
 src=tuple(range(ns))+tuple(range(nq,ns2));assert pp==Path('phase166_joint_input_ppm.private.bin').read_bytes();R=tuple(field_masses(X,pp,F(*g),Path('phase170_ppm_byte.private.bin').read_bytes(),Path('phase192_structured_local_ratio.private.bin').read_bytes(),trusted=True,select=(1,)));scale=1<<24;raw_hi=sum(ticks(1/lo,24)[1]for _,_,(lo,hi) in R);raw_lo=sum(ticks(1/hi,24)[0]for _,_,(lo,hi) in R);cap=raw_hi//(8*scale)
 W=Work(sys.maxsize,records,sec);L=Limits(sys.maxsize,records,sec);ports={(0,k):tuple(Ref.call(j,Ref.completed(0,1))for j in src)for k in range(len(G.templates))};C=Catalog(G,bank,ports,W,records,cap);done=none=0;reason=None;a=time.perf_counter()
 try:
  for i,(s,q) in enumerate(X):
   _,Z,_=span_encode(s,q);spans=tuple((x.start,x.end)for x in Z if x.kind)
   with View(G,bank,((0,s),),1,L,cache_cells=records)as V:C.observe(V,q,spans,all_ties=True,all_physical=True,independent=True)
   if not spans:none+=1
   done+=1
   if done%100==0:print('acquire',done,len(C.defs),round(time.perf_counter()-t,2),flush=True)
 except (Refused,WorkRefused,MemoryError,RecursionError) as e:reason=str(e)
 definitions=C.offers();direct={x for R0 in definitions for x in R0.independent()};direct_offers=sum(x in direct for x in definitions)
 # Private actual source receipt and exact recipe codec, no raw output.
 z=b'CQB1'+blob(bank.wire())+blob(hashlib.sha256(inp.read_bytes()).digest())+put(len(definitions))
 for x in definitions:z+=blob(x.wire(G))+put(C.defs[x])
 Path('phase235_causal_bridge_recipes.private.bin').write_bytes(z)
 return dict(scope='actual TRAIN source-only causal anonymous query recipe acquisition; no answers or TEST; complete minimum structural graph tree menu, arbitrary latent rows, all physical donor roles/ties, not all joins or physical code optima',source_frames=done,expected_frames=len(X),frames_without_copy_spans=none,distinct_recipes=len(definitions),matched_independent_offers=direct_offers,acquisition_stats=dict(C.stats),directed_query_NLL_bits=[raw_lo/scale,raw_hi/scale],max_paid_recipe_bytes=cap,acquire_seconds=time.perf_counter()-a,complete=done==len(X) and reason is None,reason=reason,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase235_causal_bridge_acquire.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
