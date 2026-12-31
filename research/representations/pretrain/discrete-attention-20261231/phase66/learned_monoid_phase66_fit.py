from pathlib import Path
from time import perf_counter
from collections import Counter
import json
from nested_expr_parser import Parser,events
from nested_semantic_heads import Model,leaves,operators
from learned_monoid_encoding import learn_group,complete_monoid,Group,Monoid
raw=Path('nested_raw_fit.raw').read_bytes();P=Parser.read(bytes.fromhex(json.load(open('nested_phase65_parser.json'))['parser']));M=Model.read(Path('nested_phase65_nested.bin').read_bytes());A=M.atoms();W=M.words();sid={a:i for i,a in enumerate(A)};O=tuple(M.head.operators);rows=[];t=perf_counter()
def convert(x):return sid[x]if isinstance(x,bytes)else(x.op,tuple(map(convert,x.children)))
Z=[]
for i,x in events(raw,P):
 Y=[j for j,w in enumerate(W)if raw.startswith(w,i)];assert len(Y)==1;Z.append((convert(x),Y[0]))
S={o:[(z[1],y)for z,y in Z if z[0]==o and all(isinstance(a,int)for a in z[1])]for o in O};G={};C={}
for o in O:
 g,r=learn_group(len(A),S[o]);G[o]=g;rows.append(dict(operator_index=O.index(o),shallow=len(S[o]),group=r));print(rows[-1],flush=True)
# Pool prior source time; allocate to unresolved/additive complement
# by actual number remaining, preserving no arbitrary op-meaning rank.
t0=perf_counter();end=t0+83.846
for j,o in enumerate(O):
 q=perf_counter()+(end-perf_counter())/(len(O)-j);m,r=complete_monoid(len(A),S[o],q);C[o]=m;rows[j]['monoid']=r;print(rows[j],flush=True)
# Absence of a decoded leaf output is explicitly no prediction;
# no arithmetic library read or fallback here.
def pred(z,H):
 if isinstance(z,int):return z
 o,X=z;v=[pred(a,H)for a in X];return H[o].predict(v)if H[o]is not None and None not in v else None
arms={};mixed={o:G[o]if G[o]is not None and G[o].total else C[o]if C[o]is not None else G[o]for o in O}
for k,H in [('group',G),('monoid',C),('mixed',mixed)]:
 Q=[(pred(z,H),y)for z,y in Z];arms[k]=dict(known=sum(x is not None for x,y in Q),correct=sum(x==y for x,y in Q),wrong=sum(x is not None and x!=y for x,y in Q),head_bytes=sum(len(v.encode())for v in H.values()if v is not None));print(k,arms[k],flush=True)
 # Representation bytes only, not full raw model CP or score.
 for i,o in enumerate(O):
  if H[o] is not None:Path(f'phase66_{k}_op{i}.bin').write_bytes(H[o].encode())
J=dict(scope='FIT-only unknown operation quotient route, raw-seen opaque symbols, no numeral meanings or TEST; algebraic representation bytes only not full raw code',rows=rows,arms=arms,seconds=perf_counter()-t);Path('learned_monoid_phase66_result.json').write_text(json.dumps(J,indent=2));print(J,flush=True)
