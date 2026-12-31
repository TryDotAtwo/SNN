"""Generic source-trained analogical retrieval QA baseline.
No semantic task labels, support IDs, relation/entity names, or test input
during fit. Exact raw answer recipes, causal lexical/structural retrieval
and proper LF-terminated positive escape. One joint model.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
from fractions import Fraction as F
from types import SimpleNamespace
from itertools import chain
from heapq import heappush,heappop
from time import perf_counter
from hashlib import sha256
from math import gcd
import re,zlib,json,argparse,resource
from pathlib import Path
from reward_transducer_search import Reader as Codec,uv,blob
from stack_condition_core import Refused

# Generic raw token boundaries; no dictionary or language-specific roles.
RX=re.compile(rb"\w+|[^\w\s]")
def tokens(x):return tuple(m.group()for m in RX.finditer(x))
def qsize(x):return len(uv(len(x)))+len(x)
def zig(n):return 2*n if n>=0 else -2*n-1
ALPH=tuple(range(256));LF=10
class AllFixed:
 def __contains__(self,x):return True
@dataclass(frozen=True)
class Row:
 group:int;facts:tuple;query:tuple;answer:bytes
def frame_row(group,prompt,answer):
 if type(prompt)is not bytes or not prompt.endswith(b"\t")or type(answer)is not bytes or not answer.endswith(b"\n")or b"\n"in answer[:-1]:raise ValueError("raw question/answer contract")
 A=prompt[:-1].split(b"\n")
 if not A or b"\t"in A[-1]or any(b"\t"in x for x in A[:-1]):raise ValueError("facts-only primary framing")
 return Row(group,tuple(tokens(x)for x in A[:-1]if x),tokens(A[-1]),answer[:-1])
def source_rows(stories):
 R=[];h=0;raw=0;groups=0
 for group,S in enumerate(stories):
  groups+=1;raw+=S.nbytes
  for f in S.frames:
   R.append(frame_row(group,f.prompt,f.answer));h=max(h,len(f.answer))
 if not R or not h:raise ValueError("nonempty source QA")
 return tuple(R),dict(rows=len(R),stories=groups,raw_story_bytes=raw,horizon=h)
def raw_document_rows(docs):
 """Causal raw story document input. Only LF and actual TAB frame
 structure used; external document ordinal is split key, no labels.
 Fact token tuples shared by all later source queries in a story."""
 R=[];raw=0;h=0;groups=0
 for group,doc in enumerate(docs):
  if type(doc)is not bytes or not doc.endswith(b"\n"):raise ValueError("complete raw story document")
  groups+=1;raw+=len(doc);facts=[]
  for line in doc[:-1].split(b"\n"):
   if b"\t" in line:
    q,a=line.split(b"\t",1)
    if not q or b"\t"in a:raise ValueError("raw source QA framing")
    R.append(Row(group,tuple(facts),tokens(q),a));h=max(h,len(a)+1)
   elif line:facts.append(tokens(line))
 if not R or not h:raise ValueError("nonempty raw source queries")
 return tuple(R),dict(rows=len(R),stories=groups,raw_story_bytes=raw,horizon=h)
def raw_docs(raw,offsets):
 O=tuple(map(int,offsets))
 if not O or O[0]!=0 or O[-1]!=len(raw)or any(b<=a for a,b in zip(O,O[1:])):raise ValueError("actual raw document offsets")
 for a,b in zip(O,O[1:]):yield raw[a:b]
def source_split(R,num=1,den=10,stories=None):
 # Fixed story-disjoint validation ratio (published conventional 10%
 # default); hash only external story ordinal, not contents or task.
 if type(num)is not int or type(den)is not int or not 0<num<den:raise ValueError("validation ratio")
 G=sorted({r.group for r in R},key=lambda j:(sha256(uv(j)).digest(),j))
 if len(G)<2:raise ValueError("story-disjoint source validation requires two stories")
 k=min(len(G)-1,max(1,(len(G)*num+den-1)//den))if stories is None else stories
 if type(k)is not int or not 0<k<len(G):raise ValueError("declared source validation story count")
 V=set(G[:k])
 return tuple(r for r in R if r.group not in V),tuple(r for r in R if r.group in V)
def ceil_log_ratio(n,d):
 if not 0<d<=n:raise ValueError("ratio")
 q=n.bit_length()-d.bit_length()
 return q+(n>d<<q) # smallest power2 >= n/d
def statistics(R,budget=None):
 # Source-only exact document incidence, token frequencies, answer literals.
 N=len(R);df=Counter();freq=Counter();A=Counter();av=set()
 for r in R:
  if budget is not None:budget.charge("source_statistics_rows")
  V=set()
  for x in chain(r.query,*r.facts):freq[x]+=1;V.add(x)
  df.update(V);A[r.answer]+=1;av.update(tokens(r.answer))
 default=max(1,ceil_log_ratio(N+1,1));idf={w:max(1,ceil_log_ratio(N+1,n+1))for w,n in df.items()}
 return freq,A,av,idf,default

def fixed_menu(freq,av):
 # Actual source-derived finite lexeme masks, no known entities or POS.
 # Geometric rank tiers give a logarithmic resource menu, not a global optimum.
 V=tuple(sorted(freq,key=lambda w:(-freq[w],w)));n=len(V);out=[];seen=set()
 for name,S in (("answer-copy",frozenset(w for w in V if w not in av)),("raw",frozenset(V)),("all-variable",frozenset())):
  if S not in seen:seen.add(S);out.append((name,S))
 k=1
 while k<n:
  S=frozenset(V[:k])
  if S not in seen:seen.add(S);out.append(("freq:"+str(k),S))
  k*=2
 return tuple(out)
def fixed_policy(name,freq,av):
 V=tuple(sorted(freq,key=lambda w:(-freq[w],w)))
 if name=="raw":return frozenset(V)
 if name=="answer-copy":return frozenset(w for w in V if w not in av)
 if name=="all-variable":return frozenset()
 if name.startswith("freq:"):return frozenset(V[:int(name[5:])])
 raise ValueError("unknown source mask policy")

def order_facts(facts,Q,fixed,idf,default,mode,limit=None):
 m=len(facts);limit=m if limit is None else min(limit,m)
 if mode==0:return tuple(range(m-1,m-1-limit,-1)) # recency
 def wt(t):return idf.get(t,default)
 if mode==1:
  A=set(Q);return tuple(sorted(range(m),key=lambda j:(-sum(wt(t)for t in A.intersection(facts[j])),-j))[:limit])
 if mode!=2:raise ValueError("retrieval order")
 # Generic graph expansion over shared exact token identity. Masked
 # variable tokens serve as anchors when available, else raw query tokens.
 A={t for t in Q if t not in fixed};variable=bool(A)
 if not A:A=set(Q)
 U=tuple(set(t for t in S if not variable or t not in fixed)for S in facts)
 post=defaultdict(list)
 for j,S in enumerate(U):
  for t in S:post[t].append(j)
 score=[sum(wt(t)for t in A.intersection(S))for S in U];left=set(range(m));H=[];out=[]
 for j,v in enumerate(score):heappush(H,(-v,-j,j))
 while left and len(out)<limit:
  a,b,j=heappop(H)
  if j not in left or -a!=score[j]:continue
  left.remove(j);out.append(j)
  for t in U[j]-A:
   A.add(t);v=wt(t)
   for k in post[t]:
    if k in left:score[k]+=v;heappush(H,(-score[k],-k,k))
 return tuple(out)

def key_of(seq,fixed,I,V):
 out=bytearray(uv(len(seq)))
 for w in seq:
  if w in fixed:out.extend(b"\0"+blob(w))
  else:
   if w not in I:I[w]=len(V);V.append(w)
   out.extend(b"\1"+uv(I[w]))
 return bytes(out)
def key_atoms(w):
 R=Codec(w);A=[]
 for _ in range(R.uint()):
  k=R.raw(1)[0]
  if k==0:
   v=R.word()
   if not v:raise ValueError("empty token")
   A.append((0,v))
  elif k==1:A.append((1,R.uint()))
  else:raise ValueError("token tag")
 if R.i!=len(R.b):raise ValueError("key extent")
 return tuple(A)
def recipe(answer,I):
 A=[];pos=0
 for m in RX.finditer(answer):
  w=m.group()
  if w not in I:continue
  if m.start()>pos:A.append((0,answer[pos:m.start()]))
  A.append((1,I[w]));pos=m.end()
 if pos<len(answer):A.append((0,answer[pos:]))
 return uv(len(A))+b"".join(bytes([t])+(blob(v)if t==0 else uv(v))for t,v in A)
def recipe_parts(w):
 R=Codec(w);A=[]
 for _ in range(R.uint()):
  t=R.raw(1)[0]
  if t==0:
   v=R.word()
   if not v or b"\n"in v or A and A[-1][0]==0:raise ValueError("canonical literal recipe")
   A.append((t,v))
  elif t==1:A.append((t,R.uint()))
  else:raise ValueError("recipe tag")
 if R.i!=len(R.b):raise ValueError("recipe extent")
 return tuple(A)
def instantiate(w,V):
 A=recipe_parts(w);out=[]
 for t,v in A:
  if t==0:out.append(v)
  elif v>=len(V):return None
  else:out.append(V[v])
 return b"".join(out)+b"\n"
def key_features(x):return Counter(chain(((0,v)for v in x),((1,u,v)for u,v in zip(x,x[1:]))))
def ratio_similarity(A,B):
 # Exact ordered unigram+bigram multiset Jaccard; no semantic labels.
 n=sum((A&B).values());d=sum(A.values())+sum(B.values())-n
 return n,d or 1

class Node:
 __slots__=("H","C")
 def __init__(self):self.H=Counter();self.C={}
class Budget:
 def __init__(self,seconds=None,records=None,logical=None):
  self.start=perf_counter();self.end=None if seconds is None else self.start+seconds;self.rc=records;self.bc=logical
  self.peak_records=self.peak_logical=0;self.work=Counter()
 def time(self):
  if self.end is not None and perf_counter()>self.end:raise Refused("source time budget")
 def admit(self,r,b):
  self.time();self.peak_records=max(self.peak_records,r);self.peak_logical=max(self.peak_logical,b)
  if self.rc is not None and r>self.rc or self.bc is not None and b>self.bc:raise Refused("named retrieval representation budget")
 def charge(self,k,n=1):self.work[k]+=n;self.time()

class Trie:
 """Sparse source raw word histogram for proper positive escape mixture."""
 def __init__(self,H):
  self.C=[{}];self.mass=[0]
  for w,n in H.items():
   q=0;self.mass[0]+=n
   for y in w:
    if y not in self.C[q]:self.C[q][y]=len(self.C);self.C.append({});self.mass.append(0)
    q=self.C[q][y];self.mass[q]+=n
 def child(self,q,y):return self.C[q].get(y,-1)if q>=0 else -1
 def kids(self,q):return self.C[q]if q>=0 else {}
 def m(self,q):return self.mass[q]if q>=0 else 0

class Prediction:
 """Exact proper finite weighted answers plus uniform byte first-LF law."""
 def __init__(self,global_H,global_trie,local_H,base_scale):
  self.G=global_H;self.GT=global_trie;self.L=local_H;self.LT=Trie(local_H);self.scale=F(base_scale)
  self.g=self.l=0;self.escape=self.scale;self.closed=False
  if sum(local_H.values(),F(0))+self.scale*(global_trie.mass[0]+1)!=1:raise RuntimeError("proper retrieval mixture")
 def total(self):return F(self.LT.m(self.l))+self.scale*self.GT.m(self.g)+self.escape
 def numerator(self,y):return F(self.LT.m(self.LT.child(self.l,y)))+self.scale*self.GT.m(self.GT.child(self.g,y))+self.escape/256
 def law(self):
  if self.closed:raise ValueError("closed answer")
  z=self.total();return tuple(self.numerator(y)/z for y in ALPH)
 def greedy_byte(self):
  if self.closed:raise ValueError("closed answer")
  K=set(self.LT.kids(self.l))|set(self.GT.kids(self.g))
  return min(K,key=lambda y:(-self.numerator(y),y))if K else 0
 def step(self,y):
  if self.closed or type(y)is not int or not 0<=y<256:raise ValueError("answer byte")
  p=self.numerator(y)/self.total();self.g=self.GT.child(self.g,y);self.l=self.LT.child(self.l,y);self.escape/=256;self.closed=y==LF;return p
 def raw(self,w):
  if not w.endswith(b"\n")or b"\n"in w[:-1]:raise ValueError("complete first-LF cylinder")
  return F(self.L.get(w,0))+self.scale*(self.G.get(w,0)+F(1,256**len(w)))
 def generate(self,horizon):
  out=bytearray()
  for _ in range(horizon):
   c=self.greedy_byte();out.append(c);self.step(c)
   if c==LF:return bytes(out),True
  return bytes(out),False

class Model:
 def __init__(self,fixed,idf,default,mode,depth,smooth,approx,horizon,glob,nodes,raw_all=False):
  self.raw_all=bool(raw_all);self.fixed_tokens=frozenset(fixed);self.fixed=AllFixed()if self.raw_all else self.fixed_tokens;self.idf=dict(idf);self.default=default;self.mode=mode;self.depth=depth;self.smooth=smooth;self.approx=approx;self.horizon=horizon
  self.G={w+b"\n":n for w,n in glob.items()};self.GT=Trie(self.G);self.N=sum(self.G.values());self.nodes=nodes
  if not self.G or any(n<=0 for n in self.G.values())or self.default<1 or mode not in (0,1,2)or depth< -1 or smooth not in (0,1)or approx not in (0,1)or horizon<1:raise ValueError("portable retrieval model")
 def _hist(self,A,V,exact):
  H=Counter()
  for i in A:
   for w,n in self.nodes[i].H.items():
    v=instantiate(w,V)
    if v is None:
     if exact:raise RuntimeError("invalid exact contextual recipe")
    else:H[v]+=n
  return H
 def _near(self,children,key):
  A=key_features(key_atoms(key));bn=0;bd=1;R=[]
  for k,j in children.items():
   n,d=ratio_similarity(A,key_features(key_atoms(k)))
   if n*bd>bn*d:bn,bd=n,d;R=[j]
   elif n and n*bd==bn*d:R.append(j)
  return R
 def compile(self,Facts,Q,limit=None):
  I={};V=[];K=[key_of(Q,self.fixed,I,V)];N=[len(V)]
  for i in order_facts(Facts,Q,self.fixed,self.idf,self.default,self.mode,limit):
   K.append(key_of(Facts[i],self.fixed,I,V));N.append(len(V))
  return (tuple(K),tuple(N),tuple(V),len(Facts))
 def retrieve(self,C,depth,with_near):
  K,N,V,m=C;hist=[];near=None;q=0
  if depth<0:return hist,near,True
  stop=min(depth+1,len(K));matched=0
  for j in range(stop):
   k=K[j];n=self.nodes[q].C.get(k);values=V[:N[j]]
   if n is None:
    if with_near:
     H=self._hist(self._near(self.nodes[q].C,k),values,False)
     if H:near=H
    break
   q=n;matched+=1;H=self._hist((q,),values,True)
   if H:hist.append(H)
  return hist,near,matched==stop and m>depth
 def mix(self,hist,smooth):
  R=defaultdict(F);beta=F(1)
  for H in reversed(hist):
   N=sum(H.values());lam=1 if smooth==0 else len(H);v=beta/(N+lam)
   for w,n in H.items():R[w]+=v*n
   beta=v*lam
  return Prediction(self.G,self.GT,dict(R),beta/(self.N+1))
 def predict_tokens(self,Facts,Q,depth=None,smooth=None,approx=None):
  depth=self.depth if depth is None else min(depth,self.depth);smooth=self.smooth if smooth is None else smooth;approx=self.approx if approx is None else approx
  if depth<0:return self.mix([],smooth)
  C=self.compile(Facts,Q,depth);hist,near,more=self.retrieve(C,depth,bool(approx))
  return self.mix(hist+([near]if near else []),smooth)
 def predict(self,prompt):
  R=frame_row(0,prompt,b"\n");return self.predict_tokens(R.facts,R.query)
 def reader(self):return RawReader(self)

 def wire(self,depth=None,smooth=None,approx=None):
  depth=self.depth if depth is None else min(depth,self.depth);smooth=self.smooth if smooth is None else smooth;approx=self.approx if approx is None else approx
  raw_all=self.raw_all if depth>=0 else False;fixed=sorted(self.fixed_tokens)if depth>=0 and not raw_all else []
  mode=self.mode if depth>=1 else 0;idf=self.idf if depth>=1 and mode!=0 else {};I=tuple(sorted((w,n)for w,n in idf.items()if n!=self.default));default=self.default if I else 1
  A=bytearray(uv(int(raw_all))+uv(mode)+uv(depth+1)+uv(smooth if depth>=0 else 0)+uv(approx if depth>=0 else 0)+uv(self.horizon)+uv(default))
  A.extend(uv(len(fixed)))
  for w in fixed:A.extend(blob(w))
  A.extend(uv(len(I)))
  for w,n in I:A.extend(blob(w)+uv(n))
  A.extend(uv(len(self.G)))
  for w,n in sorted(self.G.items()):A.extend(blob(w[:-1])+uv(n))
  # Canonical BFS ordered edge remap; prune unused deeper source layers.
  ids=[(0,-1)];remap={0:0};B=bytearray();j=0
  while j<len(ids):
   i,d=ids[j];j+=1;N=self.nodes[i];H=N.H if i else {}
   B.extend(uv(len(H)))
   for w,n in sorted(H.items()):B.extend(blob(w)+uv(n))
   C=tuple(sorted(N.C.items()))if d<depth else ();B.extend(uv(len(C)))
   for k,n in C:
    if n in remap:raise RuntimeError("context bank is a trie")
    remap[n]=len(ids);ids.append((n,d+1));B.extend(blob(k)+uv(remap[n]))
  body=bytes(A)+uv(len(ids))+bytes(B);plain=b"ARQ1\0"+body;comp=b"ARQ1\1"+zlib.compress(body,9)
  return min((plain,comp),key=lambda w:(len(w),w))
 @classmethod
 def read(cls,cp,max_body=None,canonical=True):
  if cp[:4]!=b"ARQ1"or len(cp)<6:raise ValueError("retrieval checkpoint")
  if cp[4]==0:body=cp[5:]
  elif cp[4]==1:
   Z=zlib.decompressobj();body=Z.decompress(cp[5:],0 if max_body is None else max_body+1)
   if not Z.eof or Z.unused_data or Z.unconsumed_tail:raise Refused("incomplete or excessive compressed retrieval bank")
  else:raise ValueError("retrieval mode")
  if max_body is not None and len(body)>max_body:raise Refused("retrieval bank decoded bytes")
  R=Codec(body);raw_all=R.uint();mode=R.uint();depth=R.uint()-1;smooth=R.uint();approx=R.uint();h=R.uint();default=R.uint()
  if raw_all not in (0,1):raise ValueError("raw fixed mode")
  fixed=tuple(R.word()for _ in range(R.uint()));idf={}
  if tuple(sorted(set(fixed)))!=fixed or raw_all and fixed:raise ValueError("canonical fixed lexemes")
  for _ in range(R.uint()):
   w=R.word();n=R.uint()
   if w in idf or n<1 or n==default:raise ValueError("IDF row")
   idf[w]=n
  G={}
  for _ in range(R.uint()):
   w=R.word();n=R.uint()
   if b"\n"in w or w in G or not n:raise ValueError("proper source answer histogram")
   G[w]=n
  n=R.uint()
  if not n:raise ValueError("nonempty context root")
  nodes=[Node()for _ in range(n)];parent=[None]*n;parent[0]=(-1,0)
  for i,N in enumerate(nodes):
   if parent[i]is None:raise ValueError("unreachable context node")
   d,k0=parent[i]
   for _ in range(R.uint()):
    w=R.word();c=R.uint();P=recipe_parts(w)
    if i==0 or not c or w in N.H or any(t==1 and a>=k0 for t,a in P):raise ValueError("context recipe scope")
    N.H[w]=c
   if i and not N.H:raise ValueError("empty nonroot context row")
   for _ in range(R.uint()):
    w=R.word();j=R.uint()
    if not i<j<n or parent[j]is not None or w in N.C or d>=depth:raise ValueError("context trie edge")
    k=k0
    for t,v in key_atoms(w):
     if t==0:
      if not raw_all and v not in fixed:raise ValueError("literal outside source mask")
     elif raw_all or v>k:raise ValueError("noncanonical variable bind")
     elif v==k:k+=1
    parent[j]=(d+1,k);N.C[w]=j
  if R.i!=len(R.b):raise ValueError("retrieval checkpoint extent")
  M=cls(fixed,idf,default,mode,depth,smooth,approx,h,G,nodes,raw_all)
  if canonical and M.wire()!=cp:raise ValueError("noncanonical retrieval wire")
  return M

def row_payload(R):
 return sum(qsize(r.answer)+sum(qsize(w)for w in chain(r.query,*r.facts))+len(r.facts)+1 for r in R)
class Trainer:
 """Complete source layer transaction. A resource refusal rolls back
 all newly created depth nodes; earlier completed levels untouched."""
 def __init__(self,R,fixed,idf,default,mode,horizon,G,budget,raw_all=False,external=0,rows_named=None):
  self.R=R;self.fixed=AllFixed()if raw_all else frozenset(fixed);self.raw_all=bool(raw_all);self.idf=idf;self.default=default;self.mode=mode;self.horizon=horizon;self.G=G;self.W=budget
  self.nodes=[Node()];self.depth=-1;self.states=[];self.rr=1;self.bb=sum(qsize(w)+len(uv(n))for w,n in G.items())+sum(qsize(w)for w in fixed)+sum(qsize(w)+len(uv(n))for w,n in idf.items())+(row_payload(R)if rows_named is None else rows_named)+external
  self.W.admit(self.rr,self.bb);self.max_depth=max((len(r.facts)for r in R),default=0)
  self.M=Model(fixed,idf,default,mode,-1,0,0,horizon,G,self.nodes,raw_all)
 def add(self,p,k,w):
  C=self.nodes[p].C;j=C.get(k)
  if j is None:
   j=len(self.nodes);self.W.admit(self.rr+2,self.bb+qsize(k)+len(uv(j))+2)
   self.rr+=2;self.bb+=qsize(k)+len(uv(j))+2;C[k]=j;self.nodes.append(Node())
  H=self.nodes[j].H;n=H.get(w,0);r=int(not n);b=(qsize(w)+len(uv(1))+1 if not n else len(uv(n+1))-len(uv(n)))
  self.W.admit(self.rr+r,self.bb+b);self.rr+=r;self.bb+=b;H[w]=n+1;return j
 def advance(self):
  d=self.depth+1
  if d>self.max_depth:return False
  k0=len(self.nodes);r0=self.rr;b0=self.bb;parents=set()
  try:
   if d==0:
    parents.add(0)
    for r in self.R:
     self.W.charge("source_query_rows");I={};V=[];k=key_of(r.query,self.fixed,I,V);w=recipe(r.answer,I);j=self.add(0,k,w)
     extra=sum(qsize(x)+len(uv(i))for i,x in enumerate(V))+len(uv(j))+2
     self.W.admit(self.rr+len(V)+1,self.bb+extra);self.rr+=len(V)+1;self.bb+=extra
     self.states.append([j,I,V,None])
   else:
    for r,S in zip(self.R,self.states):
     if S[3] is None:
      self.W.charge("source_fact_orders");o=order_facts(r.facts,r.query,self.fixed,self.idf,self.default,self.mode)
      b=sum(len(uv(i))for i in o);self.W.admit(self.rr+len(o),self.bb+b);self.rr+=len(o);self.bb+=b;S[3]=o
     if len(S[3])<d:continue
     self.W.charge("source_fact_rows");j,I,V,order=S;parents.add(j);before=len(V)
     k=key_of(r.facts[order[d-1]],self.fixed,I,V);w=recipe(r.answer,I);n=self.add(j,k,w)
     b=sum(qsize(x)+len(uv(i))for i,x in enumerate(V[before:],before))
     self.W.admit(self.rr+len(V)-before,self.bb+b);self.rr+=len(V)-before;self.bb+=b;S[0]=n
   self.W.time()
  except Refused:
   # All parents at previous completed deepest depth had no children.
   # New layer nodes only; state bindings need not be reused on refusal.
   for p in parents:self.nodes[p].C.clear()
   del self.nodes[k0:];self.rr=r0;self.bb=b0;self.states=[];raise
  self.depth=d;self.M.depth=d;return True

class RawReader:
 """Common adapter reader. Proper uniform prompt-byte law, conditional
 retrieval law begins only after actual tab. Prior QA ignored by this
 baseline (even generated prior answers), no oracle repair or tags.
 Prompt likelihood is not an LM comparison; only answer cylinder.
 """
 def __init__(self,M):
  self.M=M;self.facts=();self.line=b"";self.P=None;self.S=SimpleNamespace(B=SimpleNamespace(alphabet=ALPH))
 def __copy__(self):
  from copy import copy
  R=RawReader(self.M);R.facts=self.facts;R.line=self.line;R.P=None if self.P is None else copy(self.P);return R
 def law(self):return (F(1,256),)*256 if self.P is None else self.P.law()
 def greedy_byte(self):return 0 if self.P is None else self.P.greedy_byte()
 def step(self,c):
  if type(c)is not int or not 0<=c<256:raise ValueError("raw byte")
  if self.P is not None:
   p=self.P.step(c)
   if self.P.closed:self.P=None;self.line=b""
   return p
  if c==9:
   self.P=self.M.predict_tokens(self.facts,tokens(self.line));self.line=b""
  elif c==LF:
   if self.line:self.facts=self.facts+(tokens(self.line),)
   self.line=b""
  else:self.line+=bytes((c,))
  return F(1,256)

def validate(M,V,depth,budget,horizon,prepared=None):
 # All variants share one exact/near retrieval of each source validation
 # row, then distinct proper interpolation. No target used in generation.
 stats={(s,a):[0,0]for s in (0,1)for a in (0,1)};more=0;exact_rows=0
 for k,r in enumerate(V):
  budget.charge("validation_rows")
  C=M.compile(r.facts,r.query,depth)if prepared is None else prepared[k]
  H,N,m=M.retrieve(C,depth,True);more+=m;exact_rows+=bool(H)
  C0={}
  for s,a in stats:
   ah=int(bool(a and N));L=H+([N]if ah else []);sh=int(bool(s and any(len(h)!=1 for h in L)));j=(sh,ah)
   if j not in C0:
    P=M.mix(L,sh);C0[j]=P.generate(horizon)
   ans,stop=C0[j]
   stats[s,a][0]+=int(stop and ans==r.answer+b"\n");stats[s,a][1]+=int(stop)
 budget.time();return stats,more,exact_rows

def model_named(M):
 return sum(qsize(k)+len(uv(j))+1 for N in M.nodes for k,j in N.C.items())+sum(qsize(w)+len(uv(n))+1 for N in M.nodes for w,n in N.H.items())


def fit_retrieval(R,meta,calibration_seconds,refit_seconds,records=None,logical=None,cp_cap=None,validation_num=1,validation_den=10,progress=None,validation_stories=None):
 T0=perf_counter();A,V=source_split(R,validation_num,validation_den,validation_stories);H=meta["horizon"];ap=row_payload(A);vp=row_payload(V);all_payload=ap+vp
 W=Budget(max(0,calibration_seconds-(perf_counter()-T0)),records,logical);freq,G,av,idf,default=statistics(A,W);W.admit(len(G),all_payload+sum(qsize(w)+len(uv(n))for w,n in G.items()))
 prior=Model((),{},1,0,-1,0,0,H,G,[Node()],False);p=prior.mix([],0);answer,closed=p.generate(H);correct=sum(closed and answer==r.answer+b"\n"for r in V)
 cp=prior.wire();W.time();admitted=cp_cap is None or len(cp)<=cp_cap
 best=(correct,-len(cp),("prior",0,-1,0,0),cp)if admitted else None
 if progress is not None and best is not None:progress(cp,dict(policy="prior",order=0,depth=-1,smooth=0,approx=0,correct=correct,validation_rows=len(V),cp_bytes=len(cp),full_refit_complete=False))
 trials=[dict(policy="prior",order=0,depth=-1,smooth=0,approx=0,correct=correct,closed=len(V)*int(closed),validation_rows=len(V),cp_bytes=len(cp),admitted=admitted)]
 status="all offered finite source masks/orders/depths exhausted";refusals=[];configs=0
 # Actual source-derived weight/fixed menu. Each model extends complete
 # query/fact layers and validates source only. No task IDs.
 try:
  for policy,fixed in fixed_menu(freq,av):
   raw_all=policy=="raw";first=True;q_more=None
   for mode in (2,1,0):
    W.time()
    if q_more==0:break # no source validation query has deeper exact reach
    tr=None
    try:
     tr=Trainer(A,()if raw_all else fixed,idf,default,mode,H,G,W,raw_all,vp+(len(best[3])if best else 0),ap);configs+=1
     while tr.advance():
      d=tr.depth
      # q-only law identical across fact orders; no duplicate validation.
      if d==0 and not first:continue
      S,more,exact=validate(tr.M,V,d,W,H)
      if d==0:q_more=more;first=False
      for (s,a),(c,cl)in sorted(S.items()):
       z=dict(policy=policy,order=mode,depth=d,smooth=s,approx=a,correct=c,closed=cl,validation_rows=len(V),exact_context_rows=exact,deeper_validation_possible=more)
       # Full physical code price only if validation accuracy can match
       # or exceed incumbent. Lower accuracy isn't a resource impossibility.
       if best is None or c>=best[0]:
        W.time();w=tr.M.wire(d,s,a);W.time();z["cp_bytes"]=len(w);ok=cp_cap is None or len(w)<=cp_cap;z["admitted"]=ok
        if ok and (best is None or (c,-len(w))>(best[0],best[1])):
         delta=len(w)-(len(best[3])if best else 0)
         W.admit(tr.rr,tr.bb+delta);tr.bb+=delta
         best=(c,-len(w),(policy,mode,d,s,a),w)
         if progress is not None:progress(w,dict(policy=policy,order=mode,depth=d,smooth=s,approx=a,correct=c,validation_rows=len(V),cp_bytes=len(w),full_refit_complete=False))
       trials.append(z)
      if not more:break
     first=False
    except Refused as e:
     refusals.append(dict(policy=policy,order=mode,complete_depth=tr.depth if tr is not None else -1,reason=str(e)))
     status="partial offered source menu; named refusal"
     W.time() # time refusal stops calibration, memory refusal permits other configs
    finally:tr=None
 except Refused as e:status="partial offered source menu; "+str(e)
 if best is None:raise Refused("no physically admitted source validation model")
 cal_s=perf_counter()-T0;score,neg,choice,cal_cp=best
 U=Budget(refit_seconds,records,logical);F0=perf_counter();reason="complete selected all-source refit";full=False;final_cp=cal_cp
 # Recompute selected policy on all authorized source rows only.
 try:
  U.time();f,g,av2,idf2,default2=statistics(R,U);U.time();policy,mode,d,s,a=choice
  if policy=="prior":M=Model((),{},1,0,-1,0,0,H,g,[Node()],False)
  else:
   fixed=fixed_policy(policy,f,av2);raw_all=policy=="raw"
   tr=Trainer(R,()if raw_all else fixed,idf2,default2,mode,H,g,U,raw_all,len(cal_cp),all_payload)
   for _ in range(d+1):
    if not tr.advance():raise RuntimeError("selected depth exceeds full source")
   M=tr.M
  w=M.wire(d,s,a);U.time()
  if cp_cap is not None and len(w)>cp_cap:raise Refused("full-source selected actual wire exceeds cap")
  # Actual portable decoded bank must be valid, including scope refs.
  Model.read(w);U.time();final_cp=w;full=True
 except Refused as e:reason="selected all-source refit refused; retained exact calibration checkpoint: "+str(e)
 if not full:Model.read(final_cp)
 z=dict(scope="joint raw source QA analogical retrieval; no task/support labels; conditional LF answer law with uniform prompt reserve, not whole LM",source=meta,train_rows=len(A),validation_rows=len(V),
        source_story_groups=len({r.group for r in R}),validation_story_groups=len({r.group for r in V}),
        validation_ratio=[validation_num,validation_den]if validation_stories is None else None,validation_stories_contract=validation_stories,validation_policy="explicit source story panel"if validation_stories is not None else "published MemN2N 10 percent convention by default, story-disjoint adaptation",selected=dict(policy=choice[0],order=choice[1],depth=choice[2],smooth=choice[3],approx=choice[4],correct=score,validation_rows=len(V),calibration_cp_bytes=len(cal_cp)),
        calibration_status=status,configurations_started=configs,trials=trials,resource_refusals=refusals,
        full_refit_complete=full,refit_status=reason,cp_bytes=len(final_cp),cp_sha=sha256(final_cp).hexdigest(),actual_source_logical_rows_bytes=all_payload,
        calibration_seconds=cal_s,refit_seconds=perf_counter()-F0,elapsed_s=perf_counter()-T0,
        calibration_work=dict(W.work),refit_work=dict(U.work),peak_named_records=max(W.peak_records,U.peak_records),peak_named_logical=max(W.peak_logical,U.peak_logical),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 return final_cp,z

def official_stream(source,split,byte_cap=None,story_cap=None):
 # External framing adapter alone sees filenames/task labels. Learner
 # receives source rows without S.task; all20 pooled.
 from babi_raw_adapter import paths,stories,interleave
 P=paths(source,split)
 def stream(p,t):
  with p.open("rb")as f:yield from stories(f,t)
 yield from interleave({t:stream(p,t)for t,p in P.items()},byte_cap,story_cap)
def fit_cli(a):
 T=perf_counter()
 if a.raw is not None:
  if a.metadata is None:raise ValueError("raw document offsets metadata required")
  raw=Path(a.raw).read_bytes();D=json.loads(Path(a.metadata).read_text())
  O=tuple(D["offsets"]);expected=D.get("sha256",D.get("sha"))
  if expected is not None and sha256(raw).hexdigest()!=expected:raise ValueError("frozen raw source identity")
  if "bytes"in D and int(D["bytes"])!=len(raw) or "docs"in D and int(D["docs"])!=len(O)-1:raise ValueError("raw source metadata extent")
  def admitted_docs():
   total=0
   for i,doc in enumerate(raw_docs(raw,O)):
    if a.byte_cap is not None and total+len(doc)>a.byte_cap or a.story_cap is not None and i>=a.story_cap:return
    total+=len(doc);yield doc
  R,meta=raw_document_rows(admitted_docs());del raw
 else:R,meta=source_rows(official_stream(a.source,"train",a.byte_cap,a.story_cap))
 prep=perf_counter()-T
 if a.calibration_seconds<0 or a.seconds<=0 or a.calibration_seconds>a.seconds:raise ValueError("declared source budget")
 # Explicit source/selection budget; preparation charged before both.
 left=max(0,a.seconds-prep);cs=min(left,a.calibration_seconds);rs=max(0,left-cs)
 def progress(cp,z):
  Path(a.out+".partial.bin").write_bytes(cp);Path(a.out+".partial.json").write_text(json.dumps(z));print(json.dumps(dict(event="strict_source_validation_incumbent",**z)),flush=True)
 cp,z=fit_retrieval(R,meta,cs,rs,a.records,a.logical_bytes,a.cp_cap,a.validation_num,a.validation_den,progress,a.validation_stories)
 Path(a.out+".bin").write_bytes(cp);z.update(raw_frame_preparation_seconds=prep,whole_elapsed_s=perf_counter()-T,source_byte_cap=a.byte_cap,source_story_cap=a.story_cap)
 Path(a.out+".json").write_text(json.dumps(z,indent=2));return z
def prediction_lines(M,rows,mode,horizon,seconds=None):
 """Root frozen prompt-only model ABI: never read gold/task fields.
 Returns exactly one explicit status per query ID, including aborted
 or unattempted. Input framing itself is a public contract."""
 T=perf_counter();end=None if seconds is None else T+seconds;seen=set()
 def expired():return end is not None and perf_counter()>end
 def identify(i):
  if type(i)is not int or i<0 or i in seen:raise ValueError("opaque unique query ID")
  seen.add(i)
 def row(i,ans,status):return dict(id=i,answer_hex=ans.hex(),status=status)
 if mode=="fresh":
  for x in rows:
   if set(x)!={"id","prompt_hex"}:raise ValueError("prompt-only input fields")
   i=x["id"];identify(i)
   if expired():yield row(i,b"","unattempted_resource");continue
   try:
    p=bytes.fromhex(x["prompt_hex"]);P=M.predict(p);a,ok=P.generate(horizon)
    yield row(i,a,"complete"if ok else "horizon")
   except Refused:yield row(i,b"","resource_refusal")
 elif mode=="free_sequential":
  for x in rows:
   if set(x)!={"story_id","turns"}or type(x["story_id"])is not int:raise ValueError("prompt-only story fields")
   R=M.reader();blocked=None
   for z in x["turns"]:
    if set(z) not in ({"raw_hex"},{"raw_hex","query_id"}):raise ValueError("prompt-only turn fields")
    i=z.get("query_id")
    if "query_id"in z:identify(i)
    if blocked is not None or expired():
     if blocked is None:blocked="unattempted_resource"
     if i is not None:yield row(i,b"",blocked)
     continue
    u=bytes.fromhex(z["raw_hex"])
    if i is None:
     if not u.endswith(b"\n")or b"\t"in u:raise ValueError("actual narrative turn")
    elif not u.endswith(b"\t")or b"\n"in u:raise ValueError("actual current query turn")
    try:
     for c in u:R.step(c)
     if i is None:continue
     a=bytearray();closed=False
     for _ in range(horizon):
      c=R.greedy_byte();R.step(c);a.append(c)
      if c==LF:closed=True;break
     if not closed:blocked="aborted_story"
     yield row(i,bytes(a),"complete"if closed else "horizon")
    except Refused:
     blocked="unattempted_resource"
     if i is not None:yield row(i,b"","resource_refusal")
 else:raise ValueError("prompt-only prediction mode")
def predict_cli(a):
 T=perf_counter();cp=Path(a.cp).read_bytes();M=Model.read(cp,a.max_body);setup=perf_counter()-T
 h=M.horizon if a.horizon is None else a.horizon
 if type(h)is not int or h<1:raise ValueError("positive declared generation horizon")
 if a.seconds is not None and a.seconds<0:raise ValueError("inference seconds")
 left=None if a.seconds is None else max(0,a.seconds-setup);C=Counter();n=0;written=0
 with open(a.prompts,"r",encoding="utf-8")as src,open(a.out,"w",encoding="utf-8")as dest:
  for z in prediction_lines(M,(json.loads(line)for line in src if line.strip()),a.mode,h,left):
   w=json.dumps(z,separators=(",",":"));dest.write(w+"\n");n+=1;written+=len(w)+1;C[z["status"]]+=1
 return dict(scope="frozen prompt-only answer generation; no gold, no task IDs; prior QA ignored model, actual free output consumed",mode=a.mode,queries=n,status=dict(C),cp_bytes=len(cp),
             output_jsonl_bytes=written,horizon=h,cp_decode_setup_s=setup,whole_elapsed_s=perf_counter()-T,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
def main():
 p=argparse.ArgumentParser();S=p.add_subparsers(dest="cmd",required=True);a=S.add_parser("fit");g=a.add_mutually_exclusive_group(required=True);g.add_argument("--source");g.add_argument("--raw");a.add_argument("--metadata");a.add_argument("--out",required=True)
 a.add_argument("--seconds",type=float,required=True);a.add_argument("--calibration-seconds",type=float,required=True);a.add_argument("--records",type=int);a.add_argument("--logical-bytes",type=int);a.add_argument("--cp-cap",type=int)
 a.add_argument("--validation-num",type=int,default=1);a.add_argument("--validation-den",type=int,default=10);a.add_argument("--validation-stories",type=int);a.add_argument("--byte-cap",type=int);a.add_argument("--story-cap",type=int)
 a=S.add_parser("predict");a.add_argument("--cp",required=True);a.add_argument("--prompts",required=True);a.add_argument("--out",required=True);a.add_argument("--mode",choices=("fresh","free_sequential"),default="fresh");a.add_argument("--horizon",type=int);a.add_argument("--max-body",type=int);a.add_argument("--seconds",type=float)
 a=p.parse_args();print(json.dumps(fit_cli(a)if a.cmd=="fit"else predict_cli(a)),flush=True)
if __name__=="__main__":main()
