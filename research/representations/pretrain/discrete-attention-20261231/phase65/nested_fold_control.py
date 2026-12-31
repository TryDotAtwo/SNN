"""Generic learned deterministic finite fold control, no arithmetic
primitive meanings. Sparse per-opaque-op pair tables, actual code;
all-use nested DAG replay, literal raw reserve in final model."""
from collections import Counter,defaultdict
from dataclasses import dataclass
from time import perf_counter
from raw_record_schema import field,readfield
from raw_lexical_odds import put,get
@dataclass
class Fold:
 atoms:tuple
 ops:tuple
 defaults:tuple # 0 left,1 right,2+c constant label
 rows:dict # (op,a,b)->c
 def step(self,o,a,b):
  d=self.defaults[o];return self.rows.get((o,a,b),a if d==0 else b if d==1 else d-2)
 def wire(self):
  C=len(self.atoms);O=len(self.ops);assert C>0 and self.atoms==tuple(sorted(set(self.atoms))) and self.ops==tuple(sorted(set(self.ops))) and len(self.defaults)==O and all(0<=d<C+2 for d in self.defaults)
  z=b'NFT1'+put(C)+b''.join(field(a)for a in self.atoms)+put(O)+b''.join(field(o)+put(d)for o,d in zip(self.ops,self.defaults))+put(len(self.rows))
  for (o,a,b),c in sorted(self.rows.items()):
   assert 0<=o<O and 0<=a<C and 0<=b<C and 0<=c<C
   z+=put((o*C+a)*C+b)+put(c)
  return z
 @classmethod
 def read(cls,z):
  assert z[:4]==b'NFT1';n,p=get(z,4);A=[]
  for _ in range(n):a,p=readfield(z,p);A.append(a)
  C=len(A);n,p=get(z,p);O=[];D=[]
  for _ in range(n):o,p=readfield(z,p);d,p=get(z,p);O.append(o);D.append(d)
  n,p=get(z,p);R={}
  for _ in range(n):
   k,p=get(z,p);c,p=get(z,p);q,b=divmod(k,C);o,a=divmod(q,C);assert (o,a,b)not in R;R[o,a,b]=c
  M=cls(tuple(A),tuple(O),tuple(D),R);assert p==len(z)and M.wire()==z;return M

class FoldDAG:
 def __init__(self,trees,atoms,ops):
  self.a={x:i for i,x in enumerate(atoms)};self.o={x:i for i,x in enumerate(ops)};self.nodes=[];self.S={};self.uses=defaultdict(list);self.parents=defaultdict(list);self.root=[self.add(t)for t in trees]
 def add(self,t):
  q=(-1,self.a[t])if isinstance(t,bytes)else(self.o[t[0]],tuple(self.add(x)for x in t[1]))
  if q in self.S:return self.S[q]
  i=len(self.nodes);self.S[q]=i;self.nodes.append(q)
  if q[0]>=0:
   self.uses[q[0]].append(i)
   for j in q[1]:self.parents[j].append(i)
  return i
 def calc(self,M,o,ch,count=None):
  v=ch[0]
  for x in ch[1:]:
   if count is not None:count[o,v,x]+=1
   v=M.step(o,v,x)
  return v
 def all(self,M,count=None):
  V=[]
  for o,ch in self.nodes:V.append(ch if o<0 else self.calc(M,o,[V[i]for i in ch],count))
  return V
 def affected(self,o):
  S=set(self.uses[o]);q=list(S)
  for i in q:
   for j in self.parents[i]:
    if j not in S:S.add(j);q.append(j)
  return sorted(S)
 def update(self,M,V,o):
  A=self.affected(o);R=list(V)
  for j in A:
   k,ch=self.nodes[j];R[j]=self.calc(M,k,[R[i]for i in ch])
  return R,len(A)
 def pred(self,V):return tuple(V[j]for j in self.root)
def learn(trees,targets,atoms,ops,seconds):
 t=perf_counter();end=t+seconds;D=FoldDAG(trees,atoms,ops);C=len(atoms);obs=defaultdict(Counter);N=0
 for T,y in zip(trees,targets):
  if y<0 or isinstance(T,bytes)or len(T[1])!=2 or not all(isinstance(x,bytes)for x in T[1]):continue
  o=D.o[T[0]];a,b=(D.a[x]for x in T[1]);obs[o,a,b][y]+=1;N+=1
 defaults=[];R={}
 for o in range(len(ops)):
  v=[]
  for d in range(C+2):
   n=sum(c.get(a if d==0 else b if d==1 else d-2,0)for (q,a,b),c in obs.items()if q==o);v.append((n,-d,d))
  defaults.append(max(v)[2])
 M=Fold(tuple(atoms),tuple(ops),tuple(defaults),R)
 for (o,a,b),c in obs.items():
  x=max(c,key=lambda x:(c[x],-x))
  if x!=M.step(o,a,b):R[o,a,b]=x
 V=D.all(M);score=lambda v:sum(x==y for x,y in zip(D.pred(v),targets)if y>=0);cur=score(V);initial=cur;checks=0;work=len(D.nodes);log=[]
 # All actually used folds ranked by use count, no fixed mask; finite
 # candidate menu under wall budget, no global claim. Actual code ties
 # selected smaller. Raw whole score separately authoritative.
 count=Counter();D.all(M,count)
 for p,k in sorted(count.items(),key=lambda x:(-x[1],x[0])):
  if perf_counter()>=end:break
  o,a,b=p;best=(cur,-len(M.wire()),M,V)
  for c in range(C):
   if perf_counter()>=end:break
   A=dict(M.rows);d=M.defaults[o];v=a if d==0 else b if d==1 else d-2
   if c==v:A.pop(p,None)
   else:A[p]=c
   X=Fold(M.atoms,M.ops,M.defaults,A);Q,n=D.update(X,V,o);k0=score(Q);checks+=1;work+=n
   if (k0,-len(X.wire()))>best[:2]:best=(k0,-len(X.wire()),X,Q)
  if best[2].wire()!=M.wire():log.append(dict(pair=p,correct_before=cur,correct_after=best[0],bytes=len(best[2].wire())));cur,M,V=best[0],best[2],best[3]
 return M,dict(scope='learned categorical left-fold table without arithmetic primitive semantics; raw inferred target proposal only, actual full causal score separate',shallow_binary_records=N,initial_correct=initial,final_correct=cur,checks=checks,unique_nodes=len(D.nodes),exact_node_recomputes=work,changes=log,bytes=len(M.wire()),seconds=perf_counter()-t,completed=perf_counter()<end)
