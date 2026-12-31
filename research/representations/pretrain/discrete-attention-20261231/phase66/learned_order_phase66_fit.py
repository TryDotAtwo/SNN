from pathlib import Path
from time import perf_counter
from collections import Counter
import json
from nested_expr_parser import Parser,events
from learned_monoid_encoding import Group
from learned_order_encoding import learn_order,coordinate_orders,fits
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
D={};G={};summary=[];t=perf_counter()
for j,o in enumerate(O):
 X=[(z[1],y)for z,y in Z if z[0]==o and all(isinstance(a,int)for a in z[1])];M,r=learn_order(len(A),X);D[o]=M
 if M:r['extensions'],r['dp_states']=M.extensions(perf_counter()+83.846)
 p=Path(f'phase66_group_op{j}.bin');G[o]=Group.read(p.read_bytes())if p.exists()else None;summary.append(dict(index=j,order=r))
# Actual group route is used only if learned group closed. Candidate
# coordinate orders obtained from algebra, no known numeric ordering.
K=[]
for op,g in G.items():
 if g is None or not g.total:continue
 for u,s,V in coordinate_orders(g):
  B={}
  for o,m in D.items():
   if m is None or o==op:continue
   if fits(m,V):B[o]=0
   if fits(m,V,True):B[o]=1
  K.append((op,u,s,V,B))
K.sort(key=lambda x:(-len(x[-1]),x[1],x[2],x[0]));J=dict(scope='raw FIT-only learned selective order/group coordinate candidate; no supplied operator meanings or numeric atom interpretation, no TEST',rows=summary,group_coordinate_offers=len(K));
if K:
 m=len(K[0][-1]);B=[k for k in K if len(k[-1])==m];J['max_shared_compatible_ops']=m;J['maximal_coordinate_count']=len(B);J['best']=[dict(group_index=O.index(o),unit=u,shift=s,orders={str(O.index(p)):d for p,d in M.items()})for o,u,s,V,M in B]
 # Every tied coordinate hypothesis scored on same source-only nested
 # contexts; exact known outputs and wrong diagnostics, no test.
 def pred(z,o,V,M):
  if isinstance(z,int):return z
  p,X=z;a=[pred(x,o,V,M)for x in X]
  if None in a:return None
  if p==o:return G[o].predict(a)
  if p in M:return (max if M[p]else min)(a,key=lambda x:V[x])
  return None
 for r,(o,u,s,V,M)in zip(J['best'],B):
  q=[(pred(z,o,V,M),y)for z,y in Z];r.update(known=sum(x is not None for x,y in q),correct=sum(x==y for x,y in q),wrong=sum(x is not None and x!=y for x,y in q))
J['seconds']=perf_counter()-t;Path('learned_order_phase66_result.json').write_text(json.dumps(J,indent=2));print(json.dumps(J,indent=2))
