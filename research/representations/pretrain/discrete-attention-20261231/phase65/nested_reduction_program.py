"""Generic finite arithmetic/list reduction primitive prior and exact
all-use operation-code learning. No benchmark/generator import, op names
or ground-truth semantic map. Caller supplies learned raw trees."""
from collections import Counter,defaultdict
from fractions import Fraction as F
from functools import reduce
from math import gcd,lcm,prod,floor,ceil
from dataclasses import dataclass
from time import perf_counter
from raw_record_schema import field,readfield
from raw_lexical_odds import put,get

class Domain:
 def __init__(self,atoms):
  self.S=tuple(atoms);self.values=tuple(int(x.decode('ascii'))for x in self.S)
  if len(set(self.values))!=len(self.values)or any(str(v).encode()!=x for v,x in zip(self.values,self.S)):raise ValueError('canonical integer atoms')
  self.lo=min(self.values);self.hi=max(self.values);self.C=len(self.S)
  if set(self.values)!=set(range(self.lo,self.hi+1)):raise ValueError('noncontiguous numeric route refused')
  self.sid={x:i for i,x in enumerate(self.values)}
  # Generic library independent of observed operator names or count.
  self.names=('minimum','maximum','first','last','sum_mod','product_mod','xor_mod','difference_left_mod','difference_right_mod','count_mod','distinct_count_mod','gcd_mod','lcm_mod','sum_clip','product_clip','range_mod','range_clip','mean_floor','mean_ceil','mean_nearest_even','order_lower','order_upper','midpoint_floor','midpoint_ceil','midpoint_nearest_even','mode_smallest','mode_largest')+tuple('constant:'+str(v)for v in sorted(self.values))
 def mod(self,x):return self.lo+(x-self.lo)%self.C
 def clip(self,x):return min(self.hi,max(self.lo,x))
 def reduce(self,k,V):
  if not V:raise ValueError('nonempty list')
  n=len(V);name=self.names[k];x=sorted(V);m=(F(x[(n-1)//2]+x[n//2],2))
  # Values are integers; modular group uses ranks in actual domain.
  r=[v-self.lo for v in V]
  if name=='minimum':y=x[0]
  elif name=='maximum':y=x[-1]
  elif name=='first':y=V[0]
  elif name=='last':y=V[-1]
  elif name=='sum_mod':y=self.lo+sum(r)%self.C
  elif name=='product_mod':y=self.lo+prod(r)%self.C
  elif name=='xor_mod':y=self.lo+reduce(lambda a,b:a^b,r)%self.C
  elif name=='difference_left_mod':y=self.lo+reduce(lambda a,b:a-b,r)%self.C
  elif name=='difference_right_mod':y=self.lo+reduce(lambda a,b:b-a,reversed(r))%self.C
  elif name=='count_mod':y=self.lo+n%self.C
  elif name=='distinct_count_mod':y=self.lo+len(set(r))%self.C
  elif name=='gcd_mod':y=self.lo+reduce(gcd,r)%self.C
  elif name=='lcm_mod':y=self.lo+reduce(lcm,r)%self.C
  elif name=='sum_clip':y=self.clip(sum(V))
  elif name=='product_clip':y=self.clip(prod(V))
  elif name=='range_mod':y=self.lo+(x[-1]-x[0])%self.C
  elif name=='range_clip':y=self.clip(x[-1]-x[0])
  elif name=='mean_floor':y=self.clip(floor(F(sum(V),n)))
  elif name=='mean_ceil':y=self.clip(ceil(F(sum(V),n)))
  elif name=='mean_nearest_even':y=self.clip(round(F(sum(V),n)))
  elif name=='order_lower':y=x[(n-1)//2]
  elif name=='order_upper':y=x[n//2]
  elif name=='midpoint_floor':y=floor(m)
  elif name=='midpoint_ceil':y=ceil(m)
  elif name=='midpoint_nearest_even':y=round(m)
  elif name=='mode_smallest':y=min(Counter(V),key=lambda v:(-Counter(V)[v],v))
  elif name=='mode_largest':y=max(Counter(V),key=lambda v:(Counter(V)[v],v))
  elif name.startswith('constant:'):y=int(name.split(':')[1])
  else:raise ValueError('primitive')
  return self.sid[y]

@dataclass
class Program:
 atoms:tuple
 operators:tuple
 choice:tuple
 def wire(self):
  D=Domain(self.atoms);assert self.atoms==tuple(sorted(set(self.atoms)))and self.operators==tuple(sorted(set(self.operators)))and len(self.operators)==len(self.choice)
  assert all(0<=x<len(D.names)for x in self.choice)
  return b'NRP1'+put(len(self.atoms))+b''.join(field(x)for x in self.atoms)+put(len(self.operators))+b''.join(field(x)+put(k)for x,k in zip(self.operators,self.choice))
 @classmethod
 def read(cls,z):
  assert z[:4]==b'NRP1';p=4;n,p=get(z,p);A=[];O=[];K=[]
  for _ in range(n):x,p=readfield(z,p);A.append(x)
  n,p=get(z,p)
  for _ in range(n):x,p=readfield(z,p);k,p=get(z,p);O.append(x);K.append(k)
  P=cls(tuple(A),tuple(O),tuple(K));assert p==len(z)and P.wire()==z;return P

class DAG:
 """Trees: raw bytes leaf or (raw operator bytes, tuple(children)).
 Hash-cons actual subtrees; every changed operator use and its ancestors
 recomputed by exact dependency, not independent local delta."""
 def __init__(self,trees,atoms,operators):
  self.D=Domain(atoms);self.sid={s:i for i,s in enumerate(atoms)};self.oid={s:i for i,s in enumerate(operators)}
  self.nodes=[];self.keys={};self.uses=defaultdict(list);self.parents=defaultdict(list);self.root=[self.add(x)for x in trees]
 def add(self,x):
  if isinstance(x,bytes):key=(-1,self.sid[x])
  else:
   op,ch=x;key=(self.oid[op],tuple(self.add(q)for q in ch))
  if key in self.keys:return self.keys[key]
  i=len(self.nodes);self.keys[key]=i;self.nodes.append(key)
  if key[0]>=0:
   self.uses[key[0]].append(i)
   for j in key[1]:self.parents[j].append(i)
  return i
 def all(self,K):
  V=[]
  for op,x in self.nodes:
   if op<0:V.append(x)
   else:V.append(self.D.reduce(K[op],[self.D.values[V[j]]for j in x]))
  return V
 def affected(self,op):
  s=set(self.uses[op]);q=list(s)
  for i in q:
   for p in self.parents[i]:
    if p not in s:s.add(p);q.append(p)
  return tuple(sorted(s))
 def update(self,K,V,changed):
  R=list(V);A=self.affected(changed)
  for j in A:
   op,x=self.nodes[j];R[j]=self.D.reduce(K[op],[self.D.values[R[i]]for i in x])
  return R,len(A)
 def outputs(self,V):return tuple(V[j]for j in self.root)

def learn(trees,targets,atoms,operators,seconds):
 t=perf_counter();end=t+seconds;D=DAG(trees,atoms,operators);P=Domain(atoms);M=len(P.names);K=[0]*len(operators);rows=[];shallow=[]
 # All raw single-frame literal leaf observations propose each op code;
 # no supplied operator IDs, semantics map or gold fields.
 for o in range(len(operators)):
  I=[i for i,z in enumerate(trees)if isinstance(z,tuple)and z[0]==operators[o]and all(isinstance(q,bytes)for q in z[1])and targets[i]>=0]
  q=[]
  for k in range(M):
   p=0
   for i in I:
    x=trees[i];p+=P.reduce(k,[int(z)for z in x[1]])==targets[i]
   q.append((p,-len(put(k)),-k,k))
  K[o]=max(q)[-1];shallow.append(dict(operator_index=o,shallow_records=len(I),selected=K[o],best_correct=max(q)[0]))
 V=D.all(K);score=lambda v:sum(a==b for a,b in zip(D.outputs(v),targets)if b>=0)
 n=sum(x>=0 for x in targets);cur=score(V);checks=0;work=len(D.nodes);initial=cur
 # Correct count is a proposal surrogate (full raw likelihood later).
 # Pointwise perfect output stops because no other deterministic output
 # can raise any matching emitted-word probability; code fee still paid.
 while cur<n and perf_counter()<end:
  win=False
  for o in range(len(K)):
   best=(cur,-len(put(K[o])),K[o],V)
   for k in range(M):
    if perf_counter()>=end:break
    X=K.copy();X[o]=k;Q,z=D.update(X,V,o);c=score(Q);checks+=1;work+=z
    if (c,-len(put(k)))>best[:2]:best=(c,-len(put(k)),k,Q)
   if best[2]!=K[o]:
    rows.append(dict(operator_index=o,old=K[o],new=best[2],correct_before=cur,correct_after=best[0]));cur=best[0];K[o]=best[2];V=best[3];win=True
  if not win:break
 X=Program(tuple(atoms),tuple(operators),tuple(K))
 return X,dict(scope='raw inferred target proposals and exact all-use subtree update; candidate library operator selection, not arbitrary arithmetic invention',shallow=shallow,initial_correct=initial,final_correct=cur,total_raw_matches=n,primitive_candidates=M,checks=checks,changed_node_recomputes=work,unique_nodes=len(D.nodes),changes=rows,model_bytes=len(X.wire()),seconds=perf_counter()-t,complete=cur==n or perf_counter()<end)
if __name__=='__main__':
 A=(b'0',b'1',b'2');O=(b'x',b'y');T=[(b'x',(b'0',b'2')),(b'y',(b'0',b'1')),(b'x',(b'1',(b'y',(b'2',b'0'))))];Y=[2,0,1]
 P,r=learn(T,Y,A,O,1);D=DAG(T,A,O);V=D.all(P.choice);X=D.update(P.choice,V,0)[0];assert X==V and Program.read(P.wire()).wire()==P.wire();print('PASS generic program DAG',r['final_correct'])
