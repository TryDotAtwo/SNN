"""Portable raw lexical conditional trees, same causal story/query schema.
No known relation vocabulary or side graph labels. Actual learned feature
bits and target categorical counts; native full raw score external."""
from dataclasses import dataclass
from pathlib import Path
from collections import Counter,defaultdict
from fractions import Fraction as F
from math import log2
from time import perf_counter
import json
from raw_lexical_odds import put,get
from raw_record_schema import field,readfield
from binary_composition_learning import normalize
from raw_semantic_launch_world import wire as ns_wire
from clutrr_phase68_schema import Schema,WORD

def contexts(raw):
 # Declared adapter framing; activation committed at query newline,
 # regardless of whether a later answer/record is complete.
 p=0;lines=[];last=0
 for i,c in enumerate(raw):
  if c!=10:continue
  s=raw[last:i];last=i+1
  if not s:lines=[];continue
  lines.append(s)
  if len(lines)==2:yield i+1,lines[0],lines[1]

def features(S,w,q,mode):
 if mode=='global':return frozenset(b'G'+x.lower()for x in WORD.findall(w))
 paths,k=S.parse(w,q)
 if paths is None:return frozenset()
 A=set()
 for path in paths:
  for j,(d,Z) in enumerate(path):
   for h,V in enumerate(Z):
    for x in set(V):
     if mode=='bag':A.add(b'B'+x)
     else:
      # Relative positions, direction, lexical zone, no fixed path length.
      for p in (0,1 if j==0 else 2 if j==len(path)-1 else 3):A.add(b'P'+bytes([p,d,h])+x)
 return frozenset(A)

def counts(Y,I,C):
 a=[0]*C
 for i in I:a[Y[i]]+=1
 return tuple(a)
def law(a):return normalize(tuple(2*c+1 for c in a))
def loss(a):
 N=sum(a);C=len(a);m=2*N+C;return sum(c*log2(m/(2*c+1))for c in a if c)
def leafwire(a):
 A=[(i,x)for i,x in enumerate(a)if x];return b'\x00'+put(len(A))+b''.join(put(i)+put(x)for i,x in A)
def treewire(T):
 if T[0]==0:return leafwire(T[1])
 return b'\x01'+field(T[1])+treewire(T[2])+treewire(T[3])
def treeread(z,p,C):
 k=z[p];p+=1
 if not k:
  n,p=get(z,p);a=[0]*C;last=-1
  for _ in range(n):j,p=get(z,p);c,p=get(z,p);assert last<j<C and c>0;a[j]=c;last=j
  return(0,tuple(a)),p
 assert k==1;f,p=readfield(z,p);a,p=treeread(z,p,C);b,p=treeread(z,p,C);return(1,f,a,b),p
def replace(T,path,X):
 if not path:return X
 k=path[0];A=list(T);A[2+k]=replace(A[2+k],path[1:],X);return tuple(A)
def predict(T,Ft):
 while T[0]:T=T[3]if T[1]in Ft else T[2]
 return law(T[1])
@dataclass
class Head:
 base:bytes
 schema:Schema
 A:tuple
 mode:str
 T:tuple
 gate:tuple
 def wire(self):return b'CLH1'+field(self.base)+field(self.schema.wire())+put(len(self.A))+b''.join(field(a)for a in self.A)+bytes([{'global':0,'bag':1,'path':2}[self.mode]])+field(treewire(self.T))+put(self.gate[0])+put(self.gate[1])
 @classmethod
 def read(cls,z):
  assert z[:4]==b'CLH1';B,p=readfield(z,4);s,p=readfield(z,p);n,p=get(z,p);A=[]
  for _ in range(n):a,p=readfield(z,p);A.append(a)
  m=('global','bag','path')[z[p]];v,p=readfield(z,p+1);T,k=treeread(v,0,n);assert k==len(v);a,p=get(z,p);b,p=get(z,p);X=cls(B,Schema.read(s),tuple(A),m,T,(a,b));assert p==len(z)and X.wire()==z;return X
 def laws(self,rawctx):return [predict(self.T,features(self.schema,w,q,self.mode))for w,q in rawctx]

def table(raw,Z,M,Ft=None):
 # Every causal activation retained, matched observed raw suffix only.
 from collections import Counter
 R=[];Q=M.laws([(w,q)for i,w,q in Z])if Ft is None else[predict(M.T,f)for f in Ft]
 for (i,w,q),v in zip(Z,Q):
  T=Counter()
  for a,p in zip(M.A,v):
   k=min(len(a),len(raw)-i)
   if k and p and raw[i:i+k]==a[:k]:T[(k,int(k<len(a)))]+=p
  if i<len(raw):R.append((i,T))
 return ns_wire(R),sum(bool(t)for i,t in R)

def train(raw,Z,A,S,base,mode,seconds,out):
 t=perf_counter();end=t+seconds;C=len(A);Y=[]
 for i,w,q in Z:
  j=[k for k,a in enumerate(A)if raw.startswith(a,i)];assert len(j)==1;Y.append(j[0])
 F0=[features(S,w,q,mode)for i,w,q in Z];I=tuple(range(len(Y)));T=(0,counts(Y,I,C));L={():I};rows=[];checks=0;stages=[]
 def save():
  M=Head(base,S,A,mode,T,(1,1));z=M.wire();assert Head.read(z).wire()==z;N,matched=table(raw,Z,M,F0);idx=len(stages);Path(f'{out}_{idx}.head').write_bytes(z);Path(f'{out}_{idx}.nsl').write_bytes(N);loss0=sum(loss(counts(Y,I,C))for I in L.values());r=dict(stage=idx,bytes=len(z),conditional_nll=loss0,leaves=len(L),matched=matched,seconds=perf_counter()-t);stages.append(r);print(mode,r,flush=True)
 save()
 while perf_counter()<end:
  best=None
  for path,I in sorted(L.items()):
   if perf_counter()>=end:break
   A0=counts(Y,I,C);b0=loss(A0);fee0=len(leafwire(A0));F1=defaultdict(lambda:[0]*C)
   for i in I:
    for f in F0[i]:F1[f][Y[i]]+=1
   for f,b in F1.items():
    if perf_counter()>=end:break
    a=tuple(x-y for x,y in zip(A0,b));b=tuple(b)
    if not sum(a)or not sum(b):continue
    X=(1,f,(0,a),(0,b));delta=len(treewire(X))-fee0;gain=b0-loss(a)-loss(b)-8*delta;checks+=1
    z=(gain,-delta,f,path,X)
    if best is None or z[:4]>best[:4]:best=z
  if best is None or best[0]<=0:break
  g,d,f,path,X=best;I=L.pop(path);a=tuple(i for i in I if f not in F0[i]);b=tuple(i for i in I if f in F0[i]);L[path+(0,)]=a;L[path+(1,)]=b;T=replace(T,path,X);rows.append(dict(proposal_paid_gain=g,feature_bytes=len(f),delta_bytes=-d,left=len(a),right=len(b)));save()
 return dict(scope='conditional KT ticket code-paid split proposals; full raw exact selection separate',features=len(set().union(*F0)),checks=checks,steps=rows,stages=stages,seconds=perf_counter()-t,complete=perf_counter()<end)
if __name__=='__main__':
 raw=Path('clutrr_phase68_fit.raw').read_bytes();S=Schema.read(Path('clutrr_phase68_schema.bin').read_bytes());Z=list(contexts(raw));# Output bank/suffix from explicitly framed raw FIT records, no external dictionary.
 bank=tuple(sorted({z.split(b'\n')[-1]+b'\n\n'for z in raw.split(b'\n\n')if z}));B=Path('clutrr_phase68_raw_ppm_copy.bin').read_bytes();J={};t=perf_counter();end=t+83.846
 for j,k in enumerate(('global','bag','path')):
  a=(end-perf_counter())/(3-j);J[k]=train(raw,Z,bank,S,B,k,a,'clutrr_phase68_'+k)
 Path('clutrr_phase68_heads_result.json').write_text(json.dumps(J,indent=2));print('done',{k:(len(v['stages']),v['seconds'])for k,v in J.items()})
