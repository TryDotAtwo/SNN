"""Whole raw nested-reduction semantic heads from causal parser contexts.
No generator import, known op meanings or side answer labels."""
from dataclasses import dataclass
from collections import Counter,defaultdict
from fractions import Fraction as F
from pathlib import Path
from time import perf_counter
import json,hashlib,sys
from nested_reduction_program import Program,Domain,DAG,learn
from nested_fold_control import Fold,FoldDAG,learn as learn_fold
from raw_record_schema import field,readfield
from raw_lexical_odds import put,get
from binary_composition_learning import normalize
from raw_semantic_launch_world import wire

def leaves(x):
 if isinstance(x,bytes):yield x
 else:
  for c in x[1]:yield from leaves(c)
def operators(x):
 if not isinstance(x,bytes):
  yield x[0]
  for c in x[1]:yield from operators(c)

def choose_spelling(raw,Z,atoms,source_marker=b''):
 # Raw observed continuation after learned causal expression completion.
 # No gold location other than parser's actual inferred onset.
 S={b''};C=Counter()
 for i,t in Z:
  A=[a for a in atoms if raw.startswith(a,i)]
  if not A:continue
  a=max(A,key=len);j=i+len(a)
  # Adjacent literal run to next source frame (known parser marker),
  # chosen only via recurrence. Avoid storing long arbitrary suffix.
  k=raw.find(source_marker,j)if source_marker else -1
  z=raw[j:k]if k>=j else raw[j:]
  C[z]+=1
 if C:
  q=min(C,key=lambda v:(-C[v],len(field(v)),v))
  S.update(q[:k]for k in range(1,len(q)+1))
 O=[]
 for s in sorted(S):
  A=tuple(a+s for a in atoms);Y=[];n=B=0
  for i,t in Z:
   q=[j for j,v in enumerate(A)if raw.startswith(v,i)];j=max(q,key=lambda j:(len(A[j]),-j))if q else -1;Y.append(j)
   if j>=0:n+=1;B+=len(A[j])
  O.append((n,B,-len(field(s)),s,A,Y))
 x=max(O,key=lambda a:a[:3]);return x[3],x[4],x[5],[(r[3].hex(),r[0],r[1])for r in O]

@dataclass
class Prior:
 atoms:tuple
 counts:tuple
 def wire(self):return b'NPR0'+put(len(self.atoms))+b''.join(field(a)+put(c)for a,c in zip(self.atoms,self.counts))
 @classmethod
 def read(cls,z):
  assert z[:4]==b'NPR0';n,p=get(z,4);A=[];C=[]
  for _ in range(n):a,p=readfield(z,p);c,p=get(z,p);A.append(a);C.append(c)
  x=cls(tuple(A),tuple(C));assert z==x.wire()and p==len(z);return x
 def law(self):return normalize([2*c+1 for c in self.counts])

def flat_fit(trees,Y,atoms,ops):
 D=Domain(atoms);K=[];N=0;rows=[]
 for o in ops:
  I=[i for i,z in enumerate(trees)if isinstance(z,tuple)and z[0]==o and Y[i]>=0];V=[list(map(int,leaves(trees[i])))for i in I];best=None
  for k in range(len(D.names)):
   n=sum(D.reduce(k,v)==Y[i]for i,v in zip(I,V));q=(n,-len(put(k)),-k,k)
   if best is None or q>best:best=q
  K.append(best[-1]);N+=best[0];rows.append(dict(root_records=len(I),selected=best[-1],correct=best[0]))
 return Program(tuple(atoms),tuple(ops),tuple(K)),dict(scope='same primitive library but root operation on ALL raw leaves, ignores nesting; full raw objective separate',correct=N,rows=rows)
KINDS={'prior':0,'nested':1,'flat':2,'fold':3}
@dataclass
class Model:
 base:bytes
 parser:bytes
 suffix:bytes
 kind:str
 head:object
 gate:tuple
 def wire(self):
  return b'NLM1'+field(self.base)+field(self.parser)+field(self.suffix)+bytes([KINDS[self.kind]])+field(self.head.wire())+put(self.gate[0])+put(self.gate[1])
 @classmethod
 def read(cls,z):
  assert z[:4]==b'NLM1';p=4;b,p=readfield(z,p);c,p=readfield(z,p);s,p=readfield(z,p);k={v:k for k,v in KINDS.items()}[z[p]];p+=1;h,p=readfield(z,p);a,p=get(z,p);d,p=get(z,p);assert a>0 and d>0
  R=(Prior if k=='prior'else Fold if k=='fold'else Program).read(h);M=cls(b,c,s,k,R,(a,d));assert M.wire()==z and p==len(z);return M
 def atoms(self):return self.head.atoms
 def words(self):return tuple(a+self.suffix for a in self.atoms())
 def laws(self,trees):
  S=self.atoms();C=len(S);base=tuple(F(1,C)for _ in S)
  if self.kind=='prior':return [self.head.law()for _ in trees]
  H=self.head;valid=[i for i,z in enumerate(trees)if all(x in S for x in leaves(z))and all(o in (H.ops if self.kind=='fold'else H.operators)for o in operators(z))]
  X=[trees[i]for i in valid];out=[None]*len(trees)
  if self.kind=='nested':
   D=DAG(X,S,H.operators);V=D.outputs(D.all(H.choice))
  elif self.kind=='fold':
   D=FoldDAG(X,S,H.ops);V=D.pred(D.all(H))
  else:
   D=Domain(S);K=dict(zip(H.operators,H.choice));V=[D.reduce(K[z[0]],list(map(int,leaves(z))))if not isinstance(z,bytes)else S.index(z)for z in X]
  for i,v in zip(valid,V):out[i]=tuple(F(int(j==v))for j in range(C))
  # Unknown value/operation input uses proper literal native prior (raw
  # outer reserve remains positive); no target-dependent fallback.
  return [base if v is None else v for v in out]

def table(raw,Z,M):
 A=M.words();Q=M.laws([t for i,t in Z]);R=defaultdict(list)
 for (i,t),q in zip(Z,Q):
  if i<len(raw):R[i].append(q)
 rows=[]
 for i,V in sorted(R.items()):
  q=tuple(sum(p[j]for p in V)/len(V)for j in range(len(A)));assert sum(q)==1;T=Counter()
  for w,p in zip(A,q):
   k=min(len(w),len(raw)-i)
   if k and p and raw[i:i+k]==w[:k]:T[(k,int(k<len(w)))]+=p
  assert sum(T.values())<=1;rows.append((i,T))
 return wire(rows),dict(active=len(rows),matched=sum(bool(T)for i,T in rows),events=sum(len(T)for i,T in rows))

def fit(raw,Z,parser,base,source_marker,out,allowance):
 t=perf_counter();trees=[z for i,z in Z];S=tuple(sorted({a for z in trees for a in leaves(z)}));O=tuple(sorted({a for z in trees for a in operators(z)}));suffix,A,Y,menu=choose_spelling(raw,Z,S,source_marker);counts=Counter(y for y in Y if y>=0);P=Prior(S,tuple(counts[i]for i in range(len(S))))
 N,ni=learn(trees,Y,S,O,allowance);F,fi=flat_fit(trees,Y,S,O);B,bi=learn_fold(trees,Y,S,O,allowance)
 heads={'prior':P,'nested':N,'flat':F,'fold':B};res=dict(scope='raw-only learned parser and inferred continuation, generic numeric DSL prior and learned table; actual full raw renewal score later',contexts=len(Z),atoms=len(S),opaque_ops=len(O),matched=sum(y>=0 for y in Y),suffix_hex=suffix.hex(),literal_menu=menu,program=ni,flat=fi,fold=bi,arms={})
 for k,H in heads.items():
  M=Model(base,parser,suffix,k,H,(1,1));z=M.wire();assert Model.read(z).wire()==z;ns,m=table(raw,Z,M);Path(out+'_'+k+'.head').write_bytes(z);Path(out+'_'+k+'.nsl').write_bytes(ns)
  res['arms'][k]=dict(head_bytes=len(H.wire()),checkpoint_bytes_gate1=len(z),delta_bytes_gate1=len(z)-len(base),table_bytes=len(ns),table_sha=hashlib.sha256(ns).hexdigest(),**m)
 res['seconds']=perf_counter()-t;Path(out+'_result.json').write_text(json.dumps(res,indent=2));return res
