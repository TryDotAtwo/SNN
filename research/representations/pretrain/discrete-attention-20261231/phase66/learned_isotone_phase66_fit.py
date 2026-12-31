from pathlib import Path
from time import perf_counter
from collections import Counter
import json
from nested_expr_parser import Parser,events
from learned_monoid_encoding import Group
from learned_isotone_encoding import learn,profile
raw=Path('nested_raw_fit.raw').read_bytes();P=Parser.read(bytes.fromhex(json.load(open('nested_phase65_parser.json'))['parser']));S=bytes.fromhex(json.load(open('nested_phase65_result.json'))['suffix_hex']);E=events(raw,P)
def symbols(x):
 if isinstance(x,bytes):yield 0,x
 else:
  yield 1,x.op
  for c in x.children:yield from symbols(c)
Q={z for i,t in E for z in symbols(t)};A=tuple(sorted(x for k,x in Q if not k));O=tuple(sorted(x for k,x in Q if k));W=[x+S for x in A];sid={a:i for i,a in enumerate(A)}
def convert(x):return sid[x]if isinstance(x,bytes)else(x.op,tuple(map(convert,x.children)))
Z=[]
for i,x in E:
 Y=[j for j,w in enumerate(W)if raw.startswith(w,i)];assert len(Y)==1;Z.append((convert(x),Y[0]))
J=json.load(open('learned_order_phase66_result.json'));B=[];t=perf_counter()
for c in J['best']:
 g=O[c['group_index']];G=Group.read(Path(f"phase66_group_op{c['group_index']}.bin").read_bytes());m=G.moduli[0];V=tuple((c['unit']*a[0]+c['shift'])%m for a in G.A);I=tuple(V.index(i)for i in range(len(A)));orders={O[int(k)]:v for k,v in c['orders'].items()};U={};rows=[]
 for o in O:
  if o==g or o in orders:continue
  obs=[(tuple(V[a]for a in z[1]),V[y])for z,y in Z if z[0]==o and all(isinstance(a,int)for a in z[1])];u=learn(len(A),obs);U[o]=u;rows.append(dict(index=O.index(o),observations=len(obs),consistent=u is not None,bytes=len(u.encode())if u else None));
 def pred(z,mode):
  if isinstance(z,int):return z
  o,X=z;a=[pred(x,mode)for x in X]
  if None in a:return None
  if o==g:return G.predict(a)
  if o in orders:return (max if orders[o]else min)(a,key=lambda x:V[x])
  u=U.get(o)
  if u is None:return None
  l,h=u.interval(profile(len(A),[V[x]for x in a]));y=(l if mode=='lower'else h if mode=='upper'else(l+h)//2 if mode=='midfloor'else(l+h+1)//2 if mode=='midceil'else l if l==h else None)
  return I[y]if y is not None else None
 T={}
 for k in ['lower','upper','midfloor','midceil','unique']:
  R=[(pred(z,k),y)for z,y in Z];T[k]=dict(known=sum(x is not None for x,y in R),correct=sum(x==y for x,y in R),wrong=sum(x is not None and x!=y for x,y in R))
 B.append(dict(coordinate=dict(unit=c['unit'],shift=c['shift']),operations=rows,arms=T));print(B[-1],flush=True)
J=dict(scope='FIT-only ordinal monotone hypothesis, source coordinate menu only. Midpoint proposal minimax absolute rank, not measured probabilities or test. No actual model code/raw score yet.',candidates=B,seconds=perf_counter()-t);Path('learned_isotone_phase66_result.json').write_text(json.dumps(J,indent=2))
