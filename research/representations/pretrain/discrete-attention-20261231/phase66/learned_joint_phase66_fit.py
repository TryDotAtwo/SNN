from pathlib import Path
from fractions import Fraction as F
from time import perf_counter
from collections import Counter
import json
from nested_expr_parser import Parser,events
from nested_semantic_heads import table
from learned_monoid_encoding import Group
from learned_quantile_encoding import Model as Q
from learned_joint_encoding import Joint
raw=Path('nested_raw_fit.raw').read_bytes();P=Parser.read(bytes.fromhex(json.load(open('nested_phase65_parser.json'))['parser']));S=bytes.fromhex(json.load(open('nested_phase65_result.json'))['suffix_hex']);E=events(raw,P)
def symbols(x):
 if isinstance(x,bytes):yield 0,x
 else:
  yield 1,x.op
  for c in x.children:yield from symbols(c)
Q0={z for i,t in E for z in symbols(t)};A=tuple(sorted(x for k,x in Q0 if not k));O=tuple(sorted(x for k,x in Q0 if k));W=[x+S for x in A];sid={a:i for i,a in enumerate(A)}
def convert(x):return x if isinstance(x,bytes)else(x.op,tuple(map(convert,x.children)))
Z=[(i,convert(t))for i,t in E];Y=[next(j for j,w in enumerate(W)if raw.startswith(w,i))for i,t in Z];c=json.load(open('learned_order_phase66_result.json'))['best'][0];g=c['group_index'];G=Group.read(Path(f'phase66_group_op{g}.bin').read_bytes());V=tuple((c['unit']*a[0]+c['shift'])%G.moduli[0]for a in G.A);T=[0]*len(O);T[g]=1
for k,v in c['orders'].items():T[int(k)]=2+v
unknown=[i for i,x in enumerate(T)if not x];assert len(unknown)==1;T[unknown[0]]=4;B=Path('nested_raw_ppm_base.bin').read_bytes();q=Q.read(Path('learned_quantile_phase66_best.bin').read_bytes());M=Joint(B,P.pack(),S,A,O,V,c['shift'],tuple(T),q,(1,1));z=M.wire();assert Joint.read(z).wire()==z
L=M.laws([t for i,t in Z]);hits=sum(v[y]==1 for v,y in zip(L,Y));stats=dict(contexts=len(Z),deterministic=sum(max(v)==1 for v in L),correct=hits,bytes=len(z),learned_ranks=list(V),scope='FIT-only frozen-source inferred general algebraic routes; no known reducer library or supplied numeric labels');ns,a=table(raw,Z,M);Path('learned_joint_phase66.head').write_bytes(z);Path('learned_joint_phase66.nsl').write_bytes(ns);stats.update(a);Path('learned_joint_phase66_fit.json').write_text(json.dumps(stats,indent=2));print(stats)
