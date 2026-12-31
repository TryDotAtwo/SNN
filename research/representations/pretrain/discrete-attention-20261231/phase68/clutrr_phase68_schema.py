"""Raw FIT-only repeated entity/lexical role discovery. Adapter framing
is declared; no hidden graph, target ID, kinship dictionary or test.
"""
from pathlib import Path
from collections import Counter,defaultdict,deque
from itertools import permutations
from dataclasses import dataclass
from time import perf_counter
import re,json,hashlib
from raw_record_schema import field,readfield
from raw_lexical_odds import put,get
WORD=re.compile(rb"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*")

def records(raw):
 p=0
 for z in raw.split(b'\n\n'):
  if not z: p+=2;continue
  A=z.split(b'\n');assert len(A)==3
  a,b,c=A;yield p+len(a)+len(b)+2,a,b,c;p+=len(z)+2

def mentions(w,O,C):
 # Causal earliest-end nonoverlap for the declared one-byte pair menu.
 out=[];stack=[]
 for i,x in enumerate(w):
  if x==O:stack.append(i)
  elif x==C and stack:
   j=stack.pop();a=w[j+1:i]
   if a and not stack:out.append((j,i+1,a))
 return out

def qnames(w,N):
 # Literal longest nonoverlap entity names in observed query order.
 A=[]
 for a in set(N):
  start=0
  while True:
   i=w.find(a,start)
   if i<0:break
   j=i+len(a);start=i+1
   def alnum(k):return 0<=k<len(w) and chr(w[k]).isalnum() and w[k]<128
   if not alnum(i-1) and not alnum(j):A.append((i,j,a))
 A.sort(key=lambda x:(x[0],-x[1],x[2]));R=[];t=0
 for i,j,a in A:
  if i>=t:R.append(a);t=j
 return tuple(R)if len(R)==2 and R[0]!=R[1]else None

def entity_fit(R):
 cnt=Counter(x for _,w,q,y in R for x in w if x<128 and not chr(x).isalnum());V=[]
 for a,b in permutations(sorted(cnt),2):
  if cnt[a]!=cnt[b]:continue
  n=k=0;examples=0
  for i,w,q,y in R:
   z=mentions(w,a,b);k+=len(z);p=qnames(q,[a for i,j,a in z]);n+=p is not None;examples+=bool(z)
  V.append(dict(opener=a,closer=b,query_covered=n,mentions=k,records_with_mentions=examples,wire_bytes=2))
 V.sort(key=lambda r:(-r['query_covered'],-r['records_with_mentions'],-r['mentions'],r['opener'],r['closer']));return V

def edge_tokens(w,E,a,b,l,r):
 # Three actual lexical fields, generic word tokenizer; entity mentions
 # stripped from outer fields so no story-specific names in code.
 def rem(x,i,j):
  p=i;out=bytearray()
  for c,d,n in x:
   if c<i or d>j:continue
   out+=w[p:c]+b' ';p=d
  out+=w[p:j];return tuple(v.lower()for v in WORD.findall(out))
 return rem(E,l,a[0]),rem(E,a[1],b[0]),rem(E,b[1],r)

def segments(w,E,D):
 # Delimiter set is learned source proposal; delimiters IN an entity
 # excluded from actual segment boundaries.
 cut=[0];i=0
 for k,x in enumerate(w):
  while i<len(E)and E[i][1]<=k:i+=1
  if x in D and not(i<len(E)and E[i][0]<=k<E[i][1]):cut.append(k+1)
 if cut[-1]!=len(w):cut.append(len(w))
 return [(a,b,[x for x in E if a<=x[0]and x[1]<=b])for a,b in zip(cut,cut[1:])]

def graph(w,E,D,exact_only=False):
 A=defaultdict(list);N=0;S=segments(w,E,D);pair=multi=0
 for l,r,V in S:
  pair+=len(V)==2;multi+=len(V)>2
  if exact_only and len(V)!=2:continue
  for a,b in zip(V,V[1:]):
   if a[2]==b[2]:continue
   z=edge_tokens(w,E,a,b,l,r);A[a[2]].append((b[2],(0,z)));A[b[2]].append((a[2],(1,z)));N+=1
 return A,N,pair,multi

def shortest(A,q,cap=None):
 if not q:return None,0
 s,t=q;D={s:0};P=defaultdict(list);Q=deque([s])
 while Q:
  a=Q.popleft()
  if a==t:continue
  for b,x in A[a]:
   d=D[a]+1
   if b not in D:D[b]=d;Q.append(b)
   if D[b]==d:P[b].append((a,x))
 if t not in D:return None,0
 # All shortest-path descriptors on compact predecessor DAG. Actual
 # support guard from finite graph, no fabricated answer direction.
 def walk(x):
  if x==s:return [()]
  V=[]
  for a,z in P[x]:
   for p in walk(a):
    V.append(p+(z,))
    if cap is not None and len(V)>cap:return V
  return V
 return walk(t),D[t]

def delimiter_fit(R,O,C):
 D=[];W=[];cnt=Counter()
 for i,w,q,y in R:
  E=mentions(w,O,C);n=qnames(q,[a for i,j,a in E]);W.append((w,E,n));cnt.update(x for x in w if x<128 and not chr(x).isalnum()and x not in (O,C))
 def measure(S):
  cov=clean=edges=pair=multi=0;depth=Counter()
  for w,E,q in W:
   A,a,b,c=graph(w,E,S);V,k=shortest(A,q);B,*_=graph(w,E,S,True);U,j=shortest(B,q);cov+=V is not None;clean+=U is not None;edges+=a;pair+=b;multi+=c
   if V is not None:depth[k]+=1
  return dict(delimiters=list(S),covered=cov,exact_pair_path=clean,edges=edges,pair_segments=pair,multi_segments=multi,depth=dict(depth),wire_bytes=1+len(S))
 # Complete byte delimiter candidates plus empty, then greedy strict
 # structural rank extensions. No known punctuation choices supplied.
 Q=[measure(tuple())]+[measure((x,))for x in sorted(cnt)];rank=lambda z:(z['exact_pair_path'],z['covered'],z['pair_segments'],-z['multi_segments'],-z['wire_bytes']);best=max(Q,key=rank);seen={tuple(x['delimiters'])for x in Q}
 while True:
  V=[]
  for x in sorted(cnt):
   S=tuple(sorted(set(best['delimiters'])|{x}))
   if S in seen:continue
   seen.add(S);z=measure(S);Q.append(z);V.append(z)
  if not V:break
  m=max(V,key=rank)
  if rank(m)<=rank(best):break
  best=m
 return best,Q

@dataclass(frozen=True)
class Schema:
 O:int
 C:int
 D:tuple
 def wire(self):return b'CLR1'+bytes([self.O,self.C])+put(len(self.D))+bytes(self.D)
 @classmethod
 def read(cls,z):
  assert z[:4]==b'CLR1';n,p=get(z,6);s=cls(z[4],z[5],tuple(z[p:]));assert len(s.D)==n and s.wire()==z;return s
 def parse(self,w,q):
  E=mentions(w,self.O,self.C);Q=qnames(q,[a for i,j,a in E]);A,*_=graph(w,E,self.D);return shortest(A,Q)
if __name__=='__main__':
 t=perf_counter();raw=Path('clutrr_phase68_fit.raw').read_bytes();R=list(records(raw));Q=entity_fit(R);best=Q[0];D,V=delimiter_fit(R,best['opener'],best['closer']);S=Schema(best['opener'],best['closer'],tuple(D['delimiters']));assert Schema.read(S.wire()).wire()==S.wire();Path('clutrr_phase68_schema.bin').write_bytes(S.wire());J=dict(scope='raw source-visible entity query recurrence and exact-pair segmentation proposal, no hidden graph or target labels',records=len(R),entity_candidates=len(Q),entity_best=best,delimiter_candidates=len(V),delimiter_best=D,schema_bytes=len(S.wire()),seconds=perf_counter()-t);Path('clutrr_phase68_schema_result.json').write_text(json.dumps(J,indent=2));print(J)
