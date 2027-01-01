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
from partition_factor_geometry import geometry
from causal_join_emitter import View,Recipe
from dynamic_clause_memory import Ref
from learned_span_operations import SpanBank,Operation
from causal_native_package import Reader,finish
from phase165_joint_raw_grammar import blob
from raw_lexical_odds import put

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
 t=time.perf_counter();inp=Path('prontoqa_train_inputs.jsonl');X=tuple((base64.b64decode(r['source'],validate=True),base64.b64decode(r['query'],validate=True))for r in map(json.loads,inp.open()));base,bank,G,D,w,pp,g,src=load();A=json.loads(Path('phase245_latent_key_stream.json').read_text());assert A['complete'];f=min(A['families'],key=lambda r:(len(set(r['features'])),-r['all_classes_raw_upper'],r['recipe'],r['features']));ids=tuple(f['features']);R=D[f['recipe']];F0=tuple(Feature(i,Ref.call(i,Ref.completed(0,1)))for i in ids);P=Problem(G,bank,R,F0);Q=tuple(field_masses(X,pp,F(*g),Path('phase170_ppm_byte.private.bin').read_bytes(),Path('phase192_structured_local_ratio.private.bin').read_bytes(),trusted=True,select=(1,)));bits=24;S=1<<bits;W=Work(sys.maxsize,records,sec);L=Limits(sys.maxsize,records,sec);H=Panel(P,L,W,bits,hashlib.sha256(inp.read_bytes()).hexdigest(),hashlib.sha256(base).hexdigest());frames=0;reason=None
 for (s,q),(_,j,bx) in zip(X,Q):
  with View(G,bank,((0,s),),1,L,cache_cells=records)as V:H.add(V,q,bx,current(V,D,w,q,bx),object())
  frames+=1
 H.seal(len(X));G0=geometry(H,cell_cap=records-L.live,minfill=True,owner_certified=True);H.close();return dict(scope='actual source factor hypergraph geometry for fixed latent key family, Bell table cost bound not generic complexity theorem, no TEST',frames=len(X),recipe=f['recipe'],features=list(ids),geometry=G0,seconds=time.perf_counter()-t)
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase255_partition_factor_geometry.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
