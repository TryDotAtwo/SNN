"""Source-only deterministic tree constraint propagation for learned
associative exact routes and an opaque monotone unknown operation.
All latent label deductions sound under stated shared representation
and isotonicity; no completeness claim, no generator or holdout.
"""
from pathlib import Path
from time import perf_counter
from functools import lru_cache
from collections import Counter
from learned_monoid_encoding import Group
from learned_isotone_encoding import Isotone,learn,profile,dominates
import json
from nested_expr_parser import Parser,events
raw=Path('nested_raw_fit.raw').read_bytes();P=Parser.read(bytes.fromhex(json.load(open('nested_phase65_parser.json'))['parser']));S=bytes.fromhex(json.load(open('nested_phase65_result.json'))['suffix_hex']);E=events(raw,P)
def symbols(x):
 if isinstance(x,bytes):yield 0,x
 else:
  yield 1,x.op
  for c in x.children:yield from symbols(c)
Q={z for i,t in E for z in symbols(t)};A=tuple(sorted(x for k,x in Q if not k));O=tuple(sorted(x for k,x in Q if k));W=[x+S for x in A];sid={a:i for i,a in enumerate(A)};C=len(A);ALL=(1<<C)-1
c=json.load(open('learned_order_phase66_result.json'))['best'][0];g=c['group_index'];G=Group.read(Path(f'phase66_group_op{g}.bin').read_bytes());m=G.moduli[0];V=tuple((c['unit']*a[0]+c['shift'])%m for a in G.A);I=tuple(V.index(i)for i in range(C));orders={int(k):v for k,v in c['orders'].items()};U=set(range(len(O)))-{g,*orders};assert len(U)==1;unk=next(iter(U))
# Work in learned order coordinates only, with precomputed known binary
# algebra derived from learned group/coordinate route.
Gtab=tuple(tuple(V[G.predict((I[i],I[j]))]for j in range(C))for i in range(C));tables={g:Gtab,**{k:tuple(tuple((max if v else min)(i,j)for j in range(C))for i in range(C))for k,v in orders.items()}}
keys={};nodes=[];roots=[]
def intern(k):
 if k not in keys:keys[k]=len(nodes);nodes.append(k)
 return keys[k]
def add(t):return intern((-1,V[sid[t]]))if isinstance(t,bytes)else intern((O.index(t.op),tuple(map(add,t.children))))
for i,x in E:
 y=[j for j,w in enumerate(W)if raw.startswith(w,i)];assert len(y)==1;roots.append((add(x),V[y[0]]))
D=[1<<z if p<0 else ALL for p,z in nodes]
for j,y in roots:D[j]&=1<<y
assert all(D)
S0={}
for i,y in roots:
 p,X=nodes[i]
 if p==unk and all(nodes[j][0]<0 for j in X):
  q=profile(C,[nodes[j][1]for j in X]);assert q not in S0 or S0[q]==y;S0[q]=y
R=dict(S0);M=Isotone(C,tuple(sorted(R.items())));assert all(not dominates(x,y)or a<=b for x,a in R.items()for y,b in R.items())
@lru_cache(None)
def vals(a):return tuple(i for i in range(C)if a>>i&1)
@lru_cache(None)
def pair(op,a,b):
 assert a and b
 out=0;T=tables[op]
 for i in vals(a):
  for j in vals(b):out|=1<<T[i][j]
 return out
# None is identity for folding a nonempty list of domains (identity
# operation symbol need not exist for order). Repeated child positions
# relaxed independent for support; sound but not complete.
def combine(op,a,b):return b if a is None else a if b is None else pair(op,a,b)
def fold(op,A):
 q=None
 for a in A:q=combine(op,q,a)
 return q
start=perf_counter();end=start+83.846;rounds=[];status='complete fixed point';cache={}
def bounds(a):
 key=(profile(C,[vals(i)[0]for i in a]),profile(C,[vals(i)[-1]for i in a]))
 if key not in cache:
  l=M.interval(key[0])[0];h=M.interval(key[1])[1];assert l<=h;cache[key]=((1<<(h-l+1))-1)<<l
 return cache[key]
try:
 while True:
  changed=0;new={}
  # Forward support and shared root constraints.
  for i,(p,X)in enumerate(nodes):
   if perf_counter()>=end:raise TimeoutError
   if p<0:continue
   a=[D[j]for j in X];q=fold(p,a)if p in tables else bounds(a);d=D[i]&q
   if not d:raise ValueError('source inconsistent with hypothesis')
   if d!=D[i]:D[i]=d;changed+=1
  # Backward exact local support for known associative operators. Safe
  # relaxation for unknown nodes; no invented internal targets.
  for i in reversed(range(len(nodes))):
   if perf_counter()>=end:raise TimeoutError
   p,X=nodes[i]
   if p not in tables:continue
   a=[D[j]for j in X];L=[None];F=[None]*(len(a)+1)
   for v in a:L.append(combine(p,L[-1],v))
   for j in reversed(range(len(a))):F[j]=combine(p,a[j],F[j+1])
   for j,k in enumerate(X):
    oth=combine(p,L[j],F[j+1]);q=0
    for v in vals(D[k]):
     if combine(p,1<<v,oth)&D[i]:q|=1<<v
    if not q:raise ValueError('source inconsistent with hypothesis')
    if q!=D[k]:D[k]=q;changed+=1
  for i,(p,X)in enumerate(nodes):
   if p!=unk or D[i].bit_count()!=1 or any(D[j].bit_count()!=1 for j in X):continue
   q=profile(C,[vals(D[j])[0]for j in X]);y=vals(D[i])[0]
   if q in R:
    if R[q]!=y:raise ValueError('shared profile inconsistent')
   else:
    if q in new and new[q]!=y:raise ValueError('shared profile inconsistent')
    new[q]=y
  if new:
   for q,y in new.items():
    if perf_counter()>=end:raise TimeoutError
    for p,x in R.items():
     if (dominates(q,p)and y>x)or(dominates(p,q)and x>y):raise ValueError('new profile violates isotonicity')
    R[q]=y
   M=Isotone(C,tuple(sorted(R.items())));cache.clear()
  z=dict(round=len(rounds)+1,domains_changed=changed,new_profiles=len(new),profiles=len(R),singleton_nodes=sum(x.bit_count()==1 for x in D),seconds=perf_counter()-start);rounds.append(z);print(z,flush=True)
  if not changed and not new:break
except TimeoutError:status='unresolved resource limit, retained sound deductions'
except ValueError as e:status='certified inconsistent hypothesis: '+str(e)
J=dict(scope='FIT-only sound latent-domain inference under actual learned group/order plus declared monotone unknown. Local support relaxation, no heldout or arithmetic labels.',status=status,coordinate=dict(unit=c['unit'],shift=c['shift']),unknown_index=unk,nodes=len(nodes),root_records=len(roots),initial_distinct_profiles=len(S0),inferred_distinct_profiles=len(R),rounds=rounds,seconds=perf_counter()-start,logical_domains=sum(x.bit_count()for x in D));Path('learned_constraint_phase66_result.json').write_text(json.dumps(J,indent=2));Path('learned_constraint_phase66_private.json').write_text(json.dumps(dict(profiles=[[list(q),y]for q,y in sorted(R.items())],coordinate=V,unknown=unk)));print(J,flush=True)
