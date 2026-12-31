"""Source-only conventional edit-tree candidate bank for unlabelled
normalized token corpus and distinct given lemma names.

Exact LCS threshold retrieval as official SIGMORPHON20 Task2 first
stage, but canonical positive partial edit-tree semantics, actual code,
all-use corpus support and same paid selector as general capture.
No paired morphology labels, no learned language-specific rules.
"""
from dataclasses import dataclass
from collections import Counter,defaultdict
from reward_transducer_search import Meter,Refuse,uv,blob,Reader

def raw(x):return x.encode('utf-8')if isinstance(x,str)else bytes(x)
def text(x):return x if isinstance(x,str)else bytes(x).decode('utf-8','strict')

@dataclass(frozen=True)
class Tree:
 kind:int
 a:object=None
 b:object=None
 left:object=None
 right:object=None
 # 0 literal exact rewrite;1 fixed prefix/suffix recurse, copy middle;
 # 2 universal identity. Unicode scalar boundary generic decoder.
 def apply(self,w):
  if self.kind==2:return w
  if self.kind==0:return self.b if w==self.a else None
  p,s=self.a,self.b
  if len(w)<p+s:return None
  l=self.left.apply(w[:p]);r=self.right.apply(w[len(w)-s:]if s else '')
  return None if l is None or r is None else l+w[p:len(w)-s if s else len(w)]+r
 def output(self,w):
  y=self.apply(text(w));return None if y is None else raw(y)
 def run(self,w):return self.output(w)
 def body(self):
  if self.kind==2:return b'\2'
  if self.kind==0:return b'\0'+blob(raw(self.a))+blob(raw(self.b))
  if self.kind!=1 or type(self.a)is not int or type(self.b)is not int or min(self.a,self.b)<0:raise ValueError('tree')
  return b'\1'+uv(self.a)+uv(self.b)+self.left.body()+self.right.body()
 def wire(self):return b'EDT1'+self.body()
 @classmethod
 def read(cls,z):
  R=Reader(z)
  if R.raw(4)!=b'EDT1':raise ValueError('EDT1')
  def go():
   k=R.raw(1)[0]
   if k==0:return cls(0,text(R.word()),text(R.word()))
   if k==2:return cls(2)
   if k==1:return cls(1,R.uint(),R.uint(),go(),go())
   raise ValueError('tree tag')
  T=go()
  if R.i!=len(R.b)or T.wire()!=bytes(z):raise ValueError('tree extent')
  return T

def lcs(x,y,C=None):
 """Exact longest COMMON SUBSTRING (not subsequence); tie earliest
 x start then y start, generic Unicode scalar units."""
 if C is not None:C.charge(len(x)*len(y)+len(x)+len(y))
 B=[0]*(len(y)+1);n=i0=j0=0
 for i,a in enumerate(x,1):
  A=[0]*(len(y)+1)
  for j,b in enumerate(y,1):
   if a==b:
    k=A[j]=B[j-1]+1;p,q=i-k,j-k
    if k>n or k==n and(p,q)<(i0,j0):n,i0,j0=k,p,q
  B=A
 return i0,j0,n

def extract(x,y,C=None):
 x,y=text(x),text(y)
 if x==y:
  # For a complete top-level equal pair, universal identity tree.
  # Recursive exact equal FIXED-LENGTH subparts also identity.
  return Tree(2)
 i,j,n=lcs(x,y,C)
 if not n:return Tree(0,x,y)
 return Tree(1,i,len(x)-i-n,extract(x[:i],y[:j],C),extract(x[i+n:],y[j+n:],C))

@dataclass(frozen=True)
class Candidate:
 template:Tree
 schema:int
 support:tuple
 available:tuple
 mass:int
 @property
 def wire(self):return self.template.wire()
 def run(self,x):return self.template.output(x)

class Miner:
 """Exact admitted conventional candidate family:
 extracted from some plausible pair (LCS>=ceil(len lemma/2)),
 actual EDT1 bytes<=cap, >=2 distinct provided supported lemmas.
 All-use eligibility and raw hits verified before candidate yield.
 Name/resource refusal means incomplete, never prune unscanned trees.
 """
 def __init__(self,lemmas,words,counts,byte_cap,work,records,seconds=None,unicode=True):
  if not unicode:raise ValueError('conventional Unicode edit tree')
  self.L=tuple(map(text,lemmas));self.W=tuple(map(text,words));self.N=tuple(map(int,counts));self.cap=int(byte_cap);self.C=Meter(work,records,seconds);self.wid={w:i for i,w in enumerate(self.W)}
  if not self.L or any(not w for w in self.L+self.W)or len(set(self.L))!=len(self.L)or len(set(self.W))!=len(self.W)or len(self.W)!=len(self.N)or any(v<=0 for v in self.N)or self.cap<0:raise ValueError('unique nonempty source inventory')
  self.count=Counter();self.accepted={};self.stats=Counter();self.status={};self.lemma_seen=set();self.retained=0
 def pairs(self):
  # Stream each actual needle-length group. Per-lemma criterion
  # equivalent to any length-ceil(|x|/2) substring in actual word.
  G=defaultdict(list)
  for i,w in enumerate(self.L):G[(len(w)+1)//2].append(i)
  for k,L in sorted(G.items()):
   A=defaultdict(list);n=0
   for i in L:
    w=self.L[i];S={w[j:j+k]for j in range(len(w)-k+1)}
    self.C.charge((len(w)-k+1)*k)
    for s in sorted(S):
     n+=1;self.C.charge(0,len(A)+n+len(self.count)+self.retained);A[s].append(i)
   self.stats['needle_records']+=n
   for j,w in enumerate(self.W):
    self.C.charge(max(0,len(w)-k+1)*k+1);R=set()
    for p in range(len(w)-k+1):
     E=A.get(w[p:p+k],());self.C.charge(len(E));R.update(E)
    self.C.charge(0,len(A)+n+len(self.count)+len(R))
    for i in sorted(R):self.C.charge();yield i,j
 def verify(self,T):
  S=[];A=[];seen=set()
  for i,x in enumerate(self.L):
   self.C.charge(len(x)+1);y=T.apply(x)
   if not y:continue
   A.append(i);j=self.wid.get(y)
   if j is not None:S.append((i,j));seen.add(j)
  if len(S)<2:return None
  # A conventional tree is injective on its partial domain:
  # literal leaves singleton, copies preserve variable middle.
  if len(seen)!=len(S):raise AssertionError('injective edit tree')
  return Candidate(T,0,tuple(S),tuple(A),sum(self.N[j]for j in seen))
 def offer(self,route='auto'):
  if route not in ('auto','stream'):raise ValueError('stream edit-tree route')
  self.status=dict(complete=False,reason='not started',candidates=0,route='threshold_ngram_stream')
  self.count.clear();self.accepted.clear();self.stats.clear();self.lemma_seen.clear();ret=0;self.retained=0
  try:
   for i,j in self.pairs():
    self.stats['plausible_pairs']+=1;self.lemma_seen.add(i)
    T=extract(self.L[i],self.W[j],self.C);z=T.wire();self.C.charge(len(z))
    if len(z)>self.cap:continue
    if z in self.count:self.count[z]+=1;continue
    self.C.charge(0,ret+len(z)+len(self.count)+1);self.count[z]=1;ret+=len(z);self.retained=ret
    C=self.verify(T)
    if C is not None:
     ret+=len(C.support)+len(C.available)+1;self.C.charge(0,ret+len(self.count));self.retained=ret;self.accepted[z]=C;self.status['candidates']+=1;yield C
   self.status.update(complete=True,reason='finite admitted conventional edit-tree family')
  except Refuse:self.status['reason']='named refusal; unresolved candidate space'
  self.status.update(work=self.C.work,peak_named=self.C.peak,stats=dict(self.stats))
 def official_controls(self):
  """Comparable source retrieval threshold only, not legacy POS/NN
  full benchmark: official 0.05*given lemma count and min2 weights.
  Requires completed extraction, all candidates still physical cap."""
  if not self.status.get('complete'):raise Refuse('incomplete extraction control')
  return tuple(C for z,C in sorted(self.accepted.items())if self.count[z]>=2 and 20*self.count[z]>=len(self.lemma_seen))

def predictions(candidates,lemmas):
 """Set-valued morphology transfer, no supplied slot count.
 Tree IDs can also be predicted as distinct opaque slots; that is
 not equivalent to best-match gold slot score."""
 C=tuple(candidates)
 for i,x in enumerate(lemmas):
  w=raw(x);Y=sorted({y for c in C if (y:=c.run(w))})
  yield i,tuple(Y)if Y else(w,)
